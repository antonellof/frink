//! The n-gram drafters of llama.cpp's `--spec-type`: a draft copied from
//! what the prompt and the answer already said, with no second model.
//!
//! Five kinds, one file each beside this one but for the two that share a
//! search, mirroring `common/ngram-map.cpp`, `ngram-mod.cpp`,
//! `ngram-cache.cpp` and the drivers around them in
//! `common/speculative.cpp`. [`NgramDrafter`] tries the kinds asked for in
//! llama.cpp's order, whatever order they were named in, and the first
//! that has a draft is the round's.
//!
//! `tests.rs` holds every kind to the drafts llama.cpp proposes, round by
//! round.
//!
//! Three things differ, and none can change an answer, since a draft is
//! only kept where it equals the target's own draw:
//!
//! * llama-server keeps a slot's maps and counts from one request to the
//!   next. A request has no slot here, so it starts from its own prompt.
//!   The table of `ngram-mod` is shared by all requests, as there.
//! * Where `ngram-cache` has two continuations seen equally often,
//!   llama.cpp takes the one its hash table lists first, which differs by
//!   C++ library. frink takes the one seen first.
//! * `ngram-cache` reads no lookup files (`-lcs`, `-lcd`).

pub mod choice;
mod counts;
mod hashed;
mod map;
mod simple;

use crate::sampling::usable_row::UnusableRow;
use std::str::FromStr;
use std::sync::{Arc, Mutex, PoisonError};

use crate::speculative::Drafter;
use counts::Counts;
use hashed::{HashedDrafter, HashedTable};
use map::NgramMap;

/// A kind of `--spec-type ngram-*`, in the order llama.cpp tries them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum NgramKind {
    Simple,
    MapK,
    MapK4v,
    Mod,
    Cache,
}

impl NgramKind {
    pub const ALL: [NgramKind; 5] = [
        NgramKind::Simple,
        NgramKind::MapK,
        NgramKind::MapK4v,
        NgramKind::Mod,
        NgramKind::Cache,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            NgramKind::Simple => "ngram-simple",
            NgramKind::MapK => "ngram-map-k",
            NgramKind::MapK4v => "ngram-map-k4v",
            NgramKind::Mod => "ngram-mod",
            NgramKind::Cache => "ngram-cache",
        }
    }
}

impl FromStr for NgramKind {
    type Err = ();
    fn from_str(name: &str) -> Result<Self, ()> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.as_str() == name)
            .ok_or(())
    }
}

/// `--spec-ngram-{simple,map-k,map-k4v}-*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MapSizes {
    /// Tokens looked up.
    pub n: usize,
    /// Tokens drafted.
    pub m: usize,
    /// How often the key must have come up. Only `ngram-map-k4v` reads it,
    /// in llama.cpp too.
    pub min_hits: u16,
}

impl Default for MapSizes {
    fn default() -> Self {
        MapSizes {
            n: 12,
            m: 48,
            min_hits: 1,
        }
    }
}

/// `--spec-ngram-mod-*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModSizes {
    pub n_match: usize,
    pub n_min: usize,
    pub n_max: usize,
}

impl Default for ModSizes {
    fn default() -> Self {
        ModSizes {
            n_match: 24,
            n_min: 48,
            n_max: 64,
        }
    }
}

/// Which kinds draft, and their sizes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NgramParams {
    pub kinds: Vec<NgramKind>,
    pub simple: MapSizes,
    pub map_k: MapSizes,
    pub map_k4v: MapSizes,
    pub modulo: ModSizes,
}

/// What the requests of one server draft with: the parameters, and the
/// table `ngram-mod` keeps for all of them.
#[derive(Debug, Clone)]
pub struct NgramSpec {
    params: NgramParams,
    table: Option<Arc<Mutex<HashedTable>>>,
}

impl NgramSpec {
    /// `None` when no kind is asked for.
    pub fn new(mut params: NgramParams) -> Option<Self> {
        params.kinds.sort_unstable();
        params.kinds.dedup();
        if params.kinds.is_empty() {
            return None;
        }
        let table = params
            .kinds
            .contains(&NgramKind::Mod)
            .then(|| Arc::new(Mutex::new(HashedTable::new(params.modulo.n_match))));
        Some(NgramSpec { params, table })
    }

    /// The longest draft any of the kinds makes.
    pub fn n_max(&self) -> usize {
        let p = &self.params;
        let longest = p.kinds.iter().map(|kind| match kind {
            NgramKind::Simple => p.simple.m,
            NgramKind::MapK => p.map_k.m,
            NgramKind::MapK4v => p.map_k4v.m,
            NgramKind::Mod => p.modulo.n_max,
            NgramKind::Cache => counts::N_DRAFT,
        });
        longest.max().unwrap_or(0)
    }

    /// The drafter of one request. It reads the prompt when it is first
    /// asked for a draft.
    pub fn drafter(&self) -> NgramDrafter {
        NgramDrafter {
            spec: self.clone(),
            kinds: None,
            last: None,
        }
    }

    fn begin(&self, prompt: &[usize]) -> Vec<Kind> {
        let p = &self.params;
        let begun = p.kinds.iter().map(|kind| match kind {
            NgramKind::Simple => Kind::Simple(p.simple),
            NgramKind::MapK => Kind::Map(NgramMap::begin(p.map_k, true, prompt.len())),
            NgramKind::MapK4v => Kind::Map(NgramMap::begin(p.map_k4v, false, prompt.len())),
            NgramKind::Mod => {
                let table = self.table.as_ref().expect("`new` made the table");
                let drafter = HashedDrafter::begin(p.modulo, &mut locked(table), prompt);
                Kind::Mod(drafter, Arc::clone(table))
            }
            NgramKind::Cache => Kind::Cache(Counts::default()),
        });
        begun.collect()
    }
}

/// A panic while the table was held leaves at worst a poor draft.
fn locked(table: &Mutex<HashedTable>) -> std::sync::MutexGuard<'_, HashedTable> {
    table.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Debug, Clone)]
enum Kind {
    Simple(MapSizes),
    Map(NgramMap),
    Mod(HashedDrafter, Arc<Mutex<HashedTable>>),
    Cache(Counts),
}

/// The n-gram drafters of one request.
#[derive(Debug, Clone)]
pub struct NgramDrafter {
    spec: NgramSpec,
    /// `None` until the first draft.
    kinds: Option<Vec<Kind>>,
    /// Whose draft the last round's was.
    last: Option<usize>,
}

impl NgramDrafter {
    /// At most `max` tokens to follow `history`, the prompt and the answer
    /// up to and including the newest token.
    pub fn propose_tokens(&mut self, history: &[usize], max: usize) -> Vec<usize> {
        self.last = None;
        let Some((&newest, before)) = history.split_last() else {
            return Vec::new();
        };
        if max == 0 {
            return Vec::new();
        }
        // The first draft is asked for after the first token of the answer,
        // so what is before that is the prompt.
        let spec = &self.spec;
        let kinds = self.kinds.get_or_insert_with(|| spec.begin(before));
        for (at, kind) in kinds.iter_mut().enumerate() {
            let mut draft = match kind {
                Kind::Simple(sizes) => simple::draft(*sizes, history),
                Kind::Map(map) => map.draft(history),
                Kind::Mod(drafter, table) => drafter.draft(&mut locked(table), before, newest),
                Kind::Cache(counts) => counts.draft(history),
            };
            if !draft.is_empty() {
                draft.truncate(max);
                self.last = Some(at);
                return draft;
            }
        }
        Vec::new()
    }

    /// [`NgramSpec::n_max`].
    pub fn n_max(&self) -> usize {
        self.spec.n_max()
    }

    /// How many tokens of the last draft the target agreed with. Only the
    /// kind whose draft it was learns from it.
    pub fn accepted(&mut self, agreed: usize) {
        let Some((at, kinds)) = self.last.take().zip(self.kinds.as_mut()) else {
            return;
        };
        match &mut kinds[at] {
            Kind::Map(map) => map.accepted(agreed),
            Kind::Mod(drafter, table) => drafter.accepted(&mut locked(table), agreed),
            Kind::Simple(_) | Kind::Cache(_) => {}
        }
    }
}

/// The n-gram drafter first, and the draft model in the rounds it has
/// nothing for, as `common_speculative_draft` chains them.
pub struct NgramFirst<'d> {
    pub ngram: Option<NgramDrafter>,
    pub model: Option<&'d mut dyn Drafter>,
}

impl Drafter for NgramFirst<'_> {
    fn propose(
        &mut self,
        history: &[usize],
        target_hidden: &[f32],
        max_len: usize,
    ) -> Result<Vec<usize>, UnusableRow> {
        if let Some(ngram) = &mut self.ngram {
            let draft = ngram.propose_tokens(history, max_len);
            if !draft.is_empty() {
                return Ok(draft);
            }
        }
        match &mut self.model {
            Some(model) => model.propose(history, target_hidden, max_len),
            None => Ok(Vec::new()),
        }
    }
    fn target_layers(&self) -> &[usize] {
        self.model.as_ref().map_or(&[], |m| m.target_layers())
    }
    fn observe_target(&mut self, start_pos: usize, tokens: &[usize], features: &[Vec<f32>]) {
        if let Some(model) = &mut self.model {
            model.observe_target(start_pos, tokens, features);
        }
    }
    fn accepted(&mut self, agreed: usize) {
        if let Some(ngram) = &mut self.ngram {
            ngram.accepted(agreed);
        }
    }
}

#[cfg(test)]
mod tests;
