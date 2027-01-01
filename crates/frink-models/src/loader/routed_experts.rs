//! A model's routed experts, resident or behind the one expert store a
//! streamed checkpoint shares across its layers: the two passes the
//! generic loader and the dedicated engines' loaders both make, so a
//! budget means the same thing whichever of them reads the file.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use frink_core::expert_store::{ExpertKey, RangeFile};
use frink_gguf::{GgufError, ShardedGguf};
use frink_moe::ExpertWeights;

use crate::decoder::{ExpertBacking, MoeWeights};
use crate::expert_fit::Weights;

use super::expert_source::{
    note_streamed, stored_expert_specs, GgufExpertSource, StoredExpertLayout, StoredTensorSpecs,
};
use super::expert_store_build::{build_expert_store, LayerActivationCounts};
use super::tensors::{slice_quantized_rows, split_expert_tensor};
use super::LoadError;

/// Whether the engine being loaded can read a layer's experts ahead of
/// it (`FRINK_EXPERT_GATE_AHEAD=1`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GateAhead {
    /// The generic decoder: on its CPU and Metal decode bodies.
    GenericBodies,
    /// Not at all; the setting is refused naming this engine.
    Never(&'static str),
}

/// Collects each routed layer as it loads ([`Self::load_layer`]), then
/// attaches the shared store ([`Self::attach`]).
pub(crate) struct RoutedExperts {
    /// The store's byte budget; `None` keeps every expert resident.
    budget: Option<u64>,
    segments: HashMap<ExpertKey, [(usize, u64, usize); 3]>,
    layouts: BTreeMap<usize, Vec<StoredExpertLayout>>,
}

impl RoutedExperts {
    pub(crate) fn new(budget: Option<u64>) -> Self {
        Self {
            budget,
            segments: HashMap::new(),
            layouts: BTreeMap::new(),
        }
    }

    /// Layer `l`'s experts from its `[gate, up, down]` tensors. Ungated
    /// experts name their `up` tensor as the gate; a stored one then
    /// reads and holds those bytes once.
    ///
    /// With a budget they are left on disk when all three tensors are
    /// quantized, and the answer is an empty placeholder that
    /// [`Self::attach`] fills once every layer's segments are known; an
    /// F32 or BF16 tensor keeps the layer resident (the store exists for
    /// the quantized case).
    pub(crate) fn load_layer(
        &mut self,
        file: &ShardedGguf,
        l: usize,
        names: [&str; 3],
        n_experts: usize,
    ) -> Result<ExpertBacking, LoadError> {
        if self.budget.is_some() {
            let specs = names
                .iter()
                .map(|name| stored_expert_specs(file, name, n_experts))
                .collect::<Result<Vec<_>, _>>()?;
            // Any tensor the store cannot hold keeps the layer resident.
            if let Some(specs) = specs.into_iter().collect::<Option<Vec<_>>>() {
                note_streamed(file, &names)?;
                let Ok(specs) = <[StoredTensorSpecs; 3]>::try_from(specs) else {
                    unreachable!("three names give three specs")
                };
                return Ok(self.leave_on_disk(l, specs, names[0] == names[1], n_experts));
            }
        }
        let [gates, ups, downs] = names.map(|name| split_expert_tensor(file, name, n_experts));
        Ok(ExpertBacking::Resident(
            gates?
                .into_iter()
                .zip(ups?)
                .zip(downs?)
                .map(|((gate, up), down)| ExpertWeights { gate, up, down })
                .collect(),
        ))
    }

    /// [`Self::load_layer`] of a file whose gate and up are one tensor,
    /// `[gate_up, down]`, the gate's rows first.
    pub(crate) fn load_fused_layer(
        &mut self,
        file: &ShardedGguf,
        l: usize,
        names: [&str; 2],
        n_experts: usize,
    ) -> Result<ExpertBacking, LoadError> {
        if self.budget.is_some() {
            let [gate_up, down] = names.map(|name| stored_expert_specs(file, name, n_experts));
            if let (Some(gate_up), Some(down)) = (gate_up?, down?) {
                note_streamed(file, &names)?;
                let [gate, up] = gate_up.halves();
                return Ok(self.leave_on_disk(l, [gate, up, down], false, n_experts));
            }
        }
        let [fused, downs] = names.map(|name| split_expert_tensor(file, name, n_experts));
        let experts = fused?.into_iter().zip(downs?).map(|(fused, down)| {
            let half = fused.rows() / 2;
            let rows = |from: usize| {
                slice_quantized_rows(&fused, from, half)
                    .or_else(|| fused.plain_float_rows(from, half))
                    .ok_or_else(|| {
                        LoadError::UnsupportedFeature(
                            names[0].to_string(),
                            "stored in a type whose rows cannot be split into gate and up".into(),
                        )
                    })
            };
            Ok(ExpertWeights {
                gate: rows(0)?,
                up: rows(half)?,
                down,
            })
        });
        Ok(ExpertBacking::Resident(
            experts.collect::<Result<_, LoadError>>()?,
        ))
    }

    /// Notes where layer `l`'s experts lie, `aliased` where the gate is the
    /// up tensor over again, and answers the placeholder that
    /// [`Self::attach`] fills.
    fn leave_on_disk(
        &mut self,
        l: usize,
        [g, u, d]: [StoredTensorSpecs; 3],
        aliased: bool,
        n_experts: usize,
    ) -> ExpertBacking {
        let mut layouts = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let key = ExpertKey {
                layer: l as u32,
                expert: e as u32,
            };
            let segment = |t: &StoredTensorSpecs| (t.shard, t.per_expert[e].0, t.per_expert[e].1);
            let mut gate_segment = segment(&g);
            if aliased {
                gate_segment.2 = 0;
            }
            self.segments
                .insert(key, [gate_segment, segment(&u), segment(&d)]);
            let (mut gate, mut up, mut down) = (g.expert(e), u.expert(e), d.expert(e));
            gate.offset = 0;
            up.offset = gate_segment.2;
            down.offset = up.offset + up.len;
            layouts.push(StoredExpertLayout { gate, up, down });
        }
        self.layouts.insert(l, layouts);
        ExpertBacking::Resident(Vec::new())
    }

    /// Attaches the one shared store to every layer [`Self::load_layer`]
    /// left on disk; `moes[l]` is layer `l`, `None` where it routes
    /// nothing. Opening the shard files
    /// fresh ([`RangeFile`], positional reads past the file cache, not
    /// mmaps) keeps the stored experts' bytes out of the process's
    /// mapped footprint and the page cache alike.
    pub(crate) fn attach(
        self,
        file: &ShardedGguf,
        moes: &mut [Option<&mut MoeWeights>],
        ahead: GateAhead,
    ) -> Result<(), LoadError> {
        if self.segments.is_empty() {
            return Ok(());
        }
        let budget = self
            .budget
            .expect("segments are only collected under a budget") as usize;
        let io =
            frink_core::expert_store::expert_io_from_env().map_err(LoadError::InvalidSetting)?;
        let files: Result<Vec<RangeFile>, std::io::Error> = file
            .shard_paths()
            .iter()
            .map(|path| RangeFile::open(path, io))
            .collect();
        let files = files.map_err(GgufError::from)?;
        let readers = frink_core::expert_store::expert_readers_from_env()
            .map_err(LoadError::InvalidSetting)?;
        let gate_ahead =
            frink_core::expert_store::gate_ahead_from_env().map_err(LoadError::InvalidSetting)?;
        let refusal = match ahead {
            _ if !gate_ahead => None,
            GateAhead::Never(engine) => Some(format!("is not implemented for {engine}")),
            GateAhead::GenericBodies => crate::decoder::gate_ahead::backend_cannot_read_ahead().then(|| {
                "reads ahead on the CPU and Metal decode bodies only, and another GPU backend is on".to_string()
            }),
        };
        if let Some(why) = refusal {
            return Err(LoadError::InvalidSetting(format!(
                "FRINK_EXPERT_GATE_AHEAD=1 {why}"
            )));
        }
        // The policy ranks by the counters these layers' routing bumps,
        // so it reads the same `Arc`s rather than a copy.
        let counts = moes
            .iter()
            .enumerate()
            .map(|(l, moe)| {
                let moe = moe.as_ref().filter(|_| self.layouts.contains_key(&l))?;
                Some(Arc::clone(&moe.activation_counts))
            })
            .collect();
        let (profile, hot) = crate::expert_profile::open(file, &counts).unzip();
        let hotness = LayerActivationCounts::new(counts, profile);
        let all_layouts: Vec<&[StoredExpertLayout]> =
            self.layouts.values().map(Vec::as_slice).collect();
        let store = Arc::new(build_expert_store(
            GgufExpertSource {
                files,
                segments: self.segments,
            },
            &all_layouts,
            moes.len(),
            budget,
            hotness,
            readers,
            Weights::of(file),
        ));
        store.set_gate_ahead(gate_ahead);
        // Detached: it ends by itself, and with the store.
        drop(store.warm(hot.unwrap_or_default()));
        for (l, layouts) in self.layouts {
            let moe = moes[l].as_mut().expect("a layer that loaded experts");
            moe.experts = ExpertBacking::Stored {
                store: Arc::clone(&store),
                layouts,
                layer: l as u32,
            };
        }
        Ok(())
    }
}
