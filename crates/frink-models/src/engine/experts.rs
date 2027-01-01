//! What an engine says about its routed experts to somebody who looks on:
//! which layers have them, the counts of what the routers chose, the store
//! they stream through, and where the model computes.
//!
//! One method, [`super::Engine::expert_map`], and no default for it: an
//! engine that says nothing would read as one without experts.

use std::sync::Arc;

use frink_core::expert_store::StoreWatch;
use frink_core::kernel_registry::Backend;

use crate::decoder::{ExpertBacking, MoeWeights};
use crate::routing_counts::RoutingCounts;

/// One layer that routes.
#[derive(Clone)]
pub struct RoutedLayer {
    /// The layer's index in the file (`blk.N`).
    pub block: usize,
    /// Experts one token uses.
    pub used: usize,
    pub counts: Arc<RoutingCounts>,
}

/// Where a model computes, as its engine decided at load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placement {
    /// [`Backend::Cpu`] when nothing runs anywhere else.
    pub device: Backend,
    /// A sentence without its capital and full stop. With a device: what
    /// stays on the CPU. Without: why, when a device was there to be used.
    pub on_cpu: Option<String>,
}

impl Placement {
    /// An engine with no device path.
    pub(crate) fn host_only() -> Self {
        Self::host("this model's engine runs on the CPU only")
    }

    /// The host, and `why` where a device is selected.
    pub(crate) fn host(why: &str) -> Self {
        let device = frink_core::weight_matrix::active_backend();
        Placement {
            device: Backend::Cpu,
            on_cpu: device.is_accelerator().then(|| why.to_string()),
        }
    }

    /// Where a sequence started now would run, of an engine that runs whole
    /// on Metal or, `refusal` saying why, on the host.
    pub(crate) fn whole_or_host(refusal: impl FnOnce() -> Option<&'static str>) -> Self {
        #[cfg(feature = "metal")]
        if frink_core::weight_matrix::metal_dense_enabled() {
            return refusal().map_or_else(Self::whole, Self::host);
        }
        #[cfg(not(feature = "metal"))]
        let _ = refusal;
        Self::host_only()
    }

    /// An engine whose matrix products go to the selected device one at a
    /// time, with everything between them on the CPU.
    pub(crate) fn products() -> Self {
        Self::products_of("the larger matrix products")
    }

    /// As [`Self::products`], of an engine that keeps the plain matrices'
    /// products on the CPU, however large.
    pub(crate) fn quantized_products() -> Self {
        Self::products_of("the products of quantized matrices")
    }

    fn products_of(which: &str) -> Self {
        let device = frink_core::weight_matrix::active_backend();
        Placement {
            device,
            on_cpu: device.is_accelerator().then(|| {
                format!("the CPU does everything but {which}, which go to the device one at a time")
            }),
        }
    }

    /// The selected device for all of it.
    pub(crate) fn whole() -> Self {
        Placement {
            device: frink_core::weight_matrix::active_backend(),
            on_cpu: None,
        }
    }
}

impl std::fmt::Display for Placement {
    /// For a start-up line: "metal; the CPU ...".
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.device.as_str())?;
        match &self.on_cpu {
            Some(what) => write!(f, "; {what}"),
            None => Ok(()),
        }
    }
}

/// See the module docs. It holds the counts and the store, not the model.
#[derive(Clone)]
pub struct ExpertMap {
    /// In the file's order. Empty for a model that routes nothing.
    pub layers: Vec<RoutedLayer>,
    /// The store the experts stream through, when they do.
    pub store: Option<Arc<dyn StoreWatch>>,
    pub placement: Placement,
}

impl ExpertMap {
    /// A model without routed experts.
    pub(crate) fn none(placement: Placement) -> Self {
        ExpertMap {
            layers: Vec::new(),
            store: None,
            placement,
        }
    }

    /// The map of layers held as [`MoeWeights`], block by block, `None` for
    /// one that routes nothing.
    pub(crate) fn of<'a>(
        blocks: impl Iterator<Item = Option<&'a MoeWeights>>,
        placement: Placement,
    ) -> Self {
        let mut map = Self::none(placement);
        for (block, moe) in blocks.enumerate() {
            // One expert is a dense layer spelled as a routed one.
            let Some(moe) = moe.filter(|m| m.n_experts() > 1) else {
                continue;
            };
            map.layers.push(RoutedLayer {
                block,
                used: moe.activation_counts.top_k(),
                counts: Arc::clone(&moe.activation_counts),
            });
            if let ExpertBacking::Stored { store, .. } = &moe.experts {
                map.store
                    .get_or_insert_with(|| Arc::clone(store) as Arc<dyn StoreWatch>);
            }
        }
        map
    }
}
