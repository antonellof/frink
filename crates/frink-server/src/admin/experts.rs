//! `GET /admin/experts`: a mixture-of-experts model at work.
//!
//! The counters are read from outside the forward pass, at a fixed rate,
//! and no lock is waited for that an engine takes. A stream is a value the
//! connection owns and not a task, so it is gone as soon as the client is.
//! It holds the counts and a weak handle on the store: a model that is
//! swapped out goes when its last request ends, whoever still looks on.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

use axum::{
    extract::{Query, State},
    http::{HeaderName, HeaderValue, StatusCode},
    response::{sse::Event, sse::Sse, IntoResponse, Response},
    Json,
};
use frink_api::experts::*;
use frink_core::expert_store::{Residents, StoreCounters, StoreWatch};
use frink_models::routing_watch::Watching;
use frink_models::ExpertMap;
use tokio::time::Instant;

use super::{discover, json_error};
use crate::loaded::LoadId;
use crate::{ActiveModel, AppState};

/// How often the counters are read. An event goes out only if one moved.
const SAMPLE_EVERY: Duration = Duration::from_millis(100);
/// Which experts are held is read under the store's lock, so less often.
const HELD_EVERY: u32 = 5;
/// Streams at once, over the whole server.
pub(crate) const MAX_WATCHERS: usize = 8;

/// The streams that are open.
#[derive(Default)]
pub(crate) struct Watchers {
    open: AtomicUsize,
    closed: AtomicBool,
}

impl Watchers {
    /// Ends every stream: a server that stops waits for its connections.
    pub(crate) fn close(&self) {
        self.closed.store(true, Ordering::Relaxed);
    }

    fn enter(self: &Arc<Self>) -> Option<Place> {
        let before = self.open.fetch_add(1, Ordering::Relaxed);
        // One too many gives its place back as it is dropped.
        let place = Place(Arc::clone(self));
        (before < MAX_WATCHERS).then_some(place)
    }
}

/// One of the [`MAX_WATCHERS`], given back when dropped.
struct Place(Arc<Watchers>);

impl Drop for Place {
    fn drop(&mut self) {
        self.0.open.fetch_sub(1, Ordering::Relaxed);
    }
}

/// A set of experts per layer.
type Sets = Vec<BTreeSet<usize>>;

/// `n` experts' bitmap: two hex digits a byte, expert 0 the lowest bit.
fn bitmap(held: &BTreeSet<usize>, n: usize) -> String {
    let mut bytes = vec![0u8; n.div_ceil(8)];
    for &e in held.iter().filter(|&&e| e < n) {
        bytes[e / 8] |= 1 << (e % 8);
    }
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn counters(c: StoreCounters) -> ExpertsCounters {
    ExpertsCounters {
        hits: c.hits,
        misses: c.misses,
        evictions: c.evictions,
        bytes_read: c.bytes_read,
    }
}

/// What a client has been told, and where the news comes from.
struct Sampler {
    /// Block index and number of experts, layer by layer.
    layers: Vec<(usize, usize)>,
    /// While this is held the engine hands over what it would not count.
    watching: Watching,
    store: Option<Weak<dyn StoreWatch>>,
    uses: Vec<Vec<u64>>,
    counters: ExpertsCounters,
    held: Option<(Sets, Vec<(usize, usize)>)>,
    scratch: Vec<u64>,
}

impl Sampler {
    /// Looks at `map` from here on.
    fn new(map: &ExpertMap) -> Self {
        let counts: Vec<_> = map.layers.iter().map(|l| Arc::clone(&l.counts)).collect();
        let watching = Watching::start(counts);
        let mut uses = vec![Vec::new(); map.layers.len()];
        for (c, uses) in watching.counts().iter().zip(&mut uses) {
            c.known_into(uses);
        }
        let layers = map.layers.iter().zip(&uses);
        Sampler {
            layers: layers.map(|(l, uses)| (l.block, uses.len())).collect(),
            watching,
            store: map.store.as_ref().map(Arc::downgrade),
            uses,
            counters: ExpertsCounters::default(),
            held: None,
            scratch: Vec::new(),
        }
    }

    /// Uses since the last call, for the layers that have some.
    fn new_uses(&mut self) -> Vec<(usize, Vec<u64>)> {
        let mut news = Vec::new();
        for (l, c) in self.watching.counts().iter().enumerate() {
            c.known_into(&mut self.scratch);
            let told = &mut self.uses[l];
            let mut pairs = Vec::new();
            for (e, (now, told)) in self.scratch.iter().zip(told.iter_mut()).enumerate() {
                if *now > *told {
                    pairs.extend([e as u64, now - *told]);
                    *told = *now;
                }
            }
            if !pairs.is_empty() {
                news.push((l, pairs));
            }
        }
        news
    }

    fn new_counters(&mut self) -> Option<ExpertsCounters> {
        let now = counters(self.store.as_ref()?.upgrade()?.counters());
        let moved = now != self.counters;
        self.counters = now;
        moved.then_some(now)
    }

    /// The layers whose held experts are not as last told, all of them the
    /// first time.
    fn new_held(&mut self) -> Option<ExpertsHeld> {
        let now: Residents = self.store.as_ref()?.upgrade()?.try_residents()?;
        let place = |block: u32| self.layers.iter().position(|&(b, _)| b == block as usize);
        let mut sets = vec![BTreeSet::new(); self.layers.len()];
        for key in &now.keys {
            if let Some(l) = place(key.layer) {
                sets[l].insert(key.expert as usize);
            }
        }
        let reading = now.reading.iter();
        let mut reading: Vec<_> = reading
            .filter_map(|key| Some((place(key.layer)?, key.expert as usize)))
            .collect();
        reading.sort_unstable();
        let news = (sets, reading);
        if self.held.as_ref() == Some(&news) {
            return None;
        }
        let told = self.held.as_ref().map(|(sets, _)| sets);
        let changed = (0..self.layers.len()).filter(|&l| told.is_none_or(|t| t[l] != news.0[l]));
        let layers = changed
            .map(|l| (l, bitmap(&news.0[l], self.layers[l].1)))
            .collect();
        let held = ExpertsHeld {
            bytes: now.bytes,
            layers,
            reading: news.1.clone(),
        };
        self.held = Some(news);
        Some(held)
    }

    fn layers(&self, map: &ExpertMap) -> Vec<ExpertsLayer> {
        let layers = map.layers.iter().zip(&self.uses);
        let layers = layers.map(|(l, uses)| ExpertsLayer {
            block: l.block,
            experts: uses.len(),
            used: l.used,
            uses: uses.clone(),
            partial: l.counts.is_partial(),
        });
        layers.collect()
    }

    fn store(&mut self, map: &ExpertMap) -> Option<ExpertsStore> {
        let store = map.store.as_ref()?;
        self.new_counters();
        Some(ExpertsStore {
            budget_bytes: store.budget_bytes() as u64,
            experts_bytes: store.experts_bytes(&self.layers),
            counters: self.counters,
            held: self.new_held(),
        })
    }
}

/// The whole of it. An encoder has no `map`.
fn view(active: &ActiveModel, mut map: Option<(&ExpertMap, &mut Sampler)>) -> ExpertsView {
    let placement = map.as_ref().map(|(m, _)| ExpertsPlacement {
        device: m.placement.device.as_str().to_string(),
        on_cpu: m.placement.on_cpu.clone(),
        shared_memory: shared_memory(),
    });
    ExpertsView {
        model: active.name().to_string(),
        load_id: active.load.number(),
        layers: map.as_ref().map_or(Vec::new(), |(m, s)| s.layers(m)),
        placement,
        file_bytes: active.checkpoint_path.as_deref().map(discover::model_size),
        store: map.as_mut().and_then(|(m, s)| s.store(m)),
    }
}

/// Whether this machine's GPU works in the CPU's memory. `false` where this
/// build cannot say, which draws them apart.
fn shared_memory() -> bool {
    #[cfg(feature = "metal")]
    {
        static SHARED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *SHARED.get_or_init(|| frink_metal::gpu::probe_shared_memory().unwrap_or(false))
    }
    #[cfg(not(feature = "metal"))]
    false
}

/// One open stream.
struct Stream {
    state: Arc<AppState>,
    load: LoadId,
    sampler: Sampler,
    _place: Place,
    began: Instant,
    /// Samples taken.
    n: u32,
    told_at: Instant,
    ending: Option<ExpertsEnd>,
    ended: bool,
}

impl Stream {
    /// Why it is over, if it is.
    fn end(&self) -> Option<ExpertsEnd> {
        if self.state.expert_watchers.closed.load(Ordering::Relaxed) {
            return Some(ExpertsEnd::Shutdown);
        }
        match self.state.active() {
            Some(active) if active.load == self.load => None,
            Some(_) => Some(ExpertsEnd::Swapped),
            None if self.state.is_sleeping() => Some(ExpertsEnd::Asleep),
            None => Some(ExpertsEnd::Unloaded),
        }
    }

    fn change(&mut self) -> Option<ExpertsChange> {
        let held = self.n.is_multiple_of(HELD_EVERY);
        self.n = self.n.wrapping_add(1);
        let change = ExpertsChange {
            at_ms: self.began.elapsed().as_millis() as u64,
            uses: self.sampler.new_uses(),
            counters: self.sampler.new_counters(),
            held: held.then(|| self.sampler.new_held()).flatten(),
        };
        let nothing = ExpertsChange {
            at_ms: change.at_ms,
            ..Default::default()
        };
        (change != nothing).then_some(change)
    }

    /// The next event, `None` after the last.
    async fn next(&mut self) -> Option<ExpertsEvent> {
        if self.ended {
            return None;
        }
        loop {
            tokio::time::sleep(SAMPLE_EVERY).await;
            // What was used before the end is told before it, once: requests
            // on a model that was swapped out may go on for long.
            if let Some(reason) = self.ending {
                self.ended = true;
                return Some(ExpertsEvent::End { reason });
            }
            self.ending = self.end();
            if let Some(change) = self.change() {
                self.told_at = Instant::now();
                return Some(ExpertsEvent::Change(change));
            }
            if self.ending.is_some() {
                continue;
            }
            if self.told_at.elapsed() >= crate::sse::KEEPALIVE_INTERVAL {
                self.told_at = Instant::now();
                return Some(ExpertsEvent::Idle);
            }
        }
    }
}

fn frame(event: &ExpertsEvent) -> Result<Event, std::convert::Infallible> {
    Ok(crate::sse::keepalive_event(event))
}

pub(crate) async fn experts(
    State(state): State<Arc<AppState>>,
    Query(query): Query<ExpertsQuery>,
) -> Response {
    let active = match state.require_active() {
        Ok(active) => active,
        Err(refusal) => return refusal.into_response(),
    };
    let map = active.generative_opt().map(|m| m.expert_map());
    if !query.stream {
        let mut sampler = map.as_ref().map(Sampler::new);
        return Json(view(&active, map.as_ref().zip(sampler.as_mut()))).into_response();
    }
    let Some(map) = map.filter(|m| !m.layers.is_empty()) else {
        let why = format!(
            "{} has no routed experts, so there is nothing to follow",
            active.name()
        );
        return json_error(StatusCode::CONFLICT, &why, "no_routed_experts");
    };
    let Some(place) = state.expert_watchers.enter() else {
        let why = format!(
            "{MAX_WATCHERS} clients follow the experts already, the most this server allows; \
             close one"
        );
        return json_error(StatusCode::TOO_MANY_REQUESTS, &why, "too_many_watchers");
    };
    let mut sampler = Sampler::new(&map);
    let first = ExpertsEvent::View(view(&active, Some((&map, &mut sampler))));
    let now = Instant::now();
    let stream = Stream {
        load: active.load,
        state: Arc::clone(&state),
        sampler,
        _place: place,
        began: now,
        n: 1,
        told_at: now,
        ending: None,
        ended: false,
    };
    drop((active, map));
    let rest = futures_util::stream::unfold(stream, |mut stream| async move {
        let event = stream.next().await?;
        Some((frame(&event), stream))
    });
    let first = futures_util::stream::iter([frame(&first)]);
    let all = futures_util::StreamExt::chain(first, rest);
    let unbuffered = (
        HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    ([unbuffered], Sse::new(all)).into_response()
}

#[cfg(test)]
#[path = "experts_tests.rs"]
mod tests;
