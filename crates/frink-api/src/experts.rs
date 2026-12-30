//! `GET /admin/experts`: a mixture-of-experts model at work.
//!
//! Without `stream` the answer is one [`ExpertsView`]. With `?stream=true`
//! it is server-sent events, each an [`ExpertsEvent`]: the same view first,
//! then what changed, then why it ended.
//!
//! Every count is the whole server's: requests that run at once are counted
//! together, and nothing here tells them apart.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertsQuery {
    #[serde(default)]
    pub stream: bool,
}

/// The loaded model as an onlooker sees it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertsView {
    /// As `/v1/models` names it.
    pub model: String,
    /// Another number each time a model is loaded, the same one again
    /// included.
    pub load_id: u64,
    /// The layers that route, in the file's order. Empty for a model without
    /// routed experts, which has nothing to stream.
    pub layers: Vec<ExpertsLayer>,
    /// `null` for an encoder, which says nothing about it.
    pub placement: Option<ExpertsPlacement>,
    /// The model's size on disk, every part of a split file included.
    /// `null` when it did not come from a file.
    pub file_bytes: Option<u64>,
    /// `null` when the experts are not streamed: the weights are then mapped
    /// from the file or copied to memory whole, and which pages of a mapped
    /// file are in memory at a moment only the system knows.
    pub store: Option<ExpertsStore>,
}

/// One layer that routes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertsLayer {
    /// The layer's index in the file.
    pub block: usize,
    /// How many experts it has.
    pub experts: usize,
    /// How many of them one token uses.
    pub used: usize,
    /// How often each was used since the model was loaded, as far as it was
    /// counted.
    pub uses: Vec<u64>,
    /// Some choices were not counted: the paths that route a whole batch on
    /// the device report them only while somebody watches.
    pub partial: bool,
}

/// Where the model computes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertsPlacement {
    /// `cpu`, `metal`, `cuda`, ...
    pub device: String,
    /// With a device: what stays on the CPU. On the CPU: why, when a device
    /// was there to be used.
    pub on_cpu: Option<String>,
    /// CPU and GPU use the same memory.
    pub shared_memory: bool,
}

/// The bounded store streamed experts are held in.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertsStore {
    pub budget_bytes: u64,
    /// All routed experts of the model.
    pub experts_bytes: u64,
    pub counters: ExpertsCounters,
    /// `null` while the store was busy; a stream sends it when it is not.
    pub held: Option<ExpertsHeld>,
}

/// The store's counters since the model was loaded.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertsCounters {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub bytes_read: u64,
}

/// Which experts are in memory.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertsHeld {
    pub bytes: u64,
    /// Pairs of an index into `layers` and that layer's bitmap: two hex
    /// digits a byte, expert 0 the lowest bit of the first. The view names
    /// every layer, a change those that are not as they were.
    pub layers: Vec<(usize, String)>,
    /// Pairs of an index into `layers` and an expert whose read was started
    /// ahead of its use. A read nobody announced is not here.
    pub reading: Vec<(usize, usize)>,
}

/// One event of the stream, told apart by `type`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ExpertsEvent {
    /// The first event.
    View(ExpertsView),
    /// What is not as the events before it said.
    Change(ExpertsChange),
    /// Nothing happened for a while.
    Idle,
    /// The last event.
    End { reason: ExpertsEnd },
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertsChange {
    /// Milliseconds since the stream began.
    pub at_ms: u64,
    /// Pairs of an index into `layers` and that layer's news: expert, uses
    /// since the last event, expert, uses, ...
    pub uses: Vec<(usize, Vec<u64>)>,
    /// `null` when no counter moved.
    pub counters: Option<ExpertsCounters>,
    /// `null` when the same experts are held and being read, or when the
    /// store was busy.
    pub held: Option<ExpertsHeld>,
}

/// Why a stream ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertsEnd {
    /// Another model, or the same one again, was loaded.
    Swapped,
    Unloaded,
    Asleep,
    Shutdown,
}
