//! Which of llama.cpp's two CPU attention graphs a run takes:
//! `cparams.flash_attn` in `build_attn_mha` (`llama-graph.cpp`).
//!
//! | graph | K and V | kernels |
//! |---|---|---|
//! | [`AttnGraph::Flash`] | an f32 half is cast to f16 first ([`KvTypes::attention`]) | [`super::ggml_fa`] |
//! | [`AttnGraph::FlashAsStored`] | as stored | [`super::ggml_fa`] |
//! | [`AttnGraph::MulMat`] | f32, as stored | [`super::ggml_kq`] |

use crate::kv_store::{KvDtype, KvTypes};

/// `llama_flash_attn_type`, what `-fa` takes. llama.cpp resolves `auto`
/// to on wherever the op runs on its layer's device, which the CPU
/// always does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FlashAttn {
    #[default]
    Auto,
    On,
    Off,
}

/// The graph one batch's attention runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnGraph {
    /// `ggml_flash_attn_ext`.
    Flash,
    /// The same op built outside `build_attn_mha`, which is what casts an
    /// f32 K or V: MiniMax-M3's sparse layers (`build_attn_msa_fa`,
    /// `minimax-m3.cpp`).
    FlashAsStored,
    /// `mul_mat(k, q)`, `soft_max_ext`, `mul_mat(v^T, kq)`, for a ubatch
    /// of `n_tokens` (1 for a decode step), which picks the kernel of
    /// the second product. `first_cell` is the llama.cpp cache cell of
    /// the first K/V row handed over: a key's cell picks the lane its
    /// terms are summed in, and a windowed cache that dropped rows no
    /// longer starts at cell 0.
    ///
    /// `packed_q` says Q reaches the first product contiguous, which most
    /// graphs' does not ([`AttnGraph::with_packed_q`]).
    MulMat {
        n_tokens: usize,
        first_cell: usize,
        packed_q: bool,
    },
}

impl AttnGraph {
    /// This graph over rows whose first one sits in cell `cell`.
    #[must_use]
    pub fn from_cell(self, cell: usize) -> Self {
        match self {
            Self::Flash | Self::FlashAsStored => self,
            Self::MulMat {
                n_tokens, packed_q, ..
            } => Self::MulMat {
                n_tokens,
                first_cell: cell,
                packed_q,
            },
        }
    }

    /// This graph over a Q that was permuted once already, head before
    /// token, so that `build_attn_mha`'s own permutation makes it
    /// contiguous again: multi-head latent attention with K absorbed
    /// into Q (`glm5-next.cpp`, `q_absorbed`). `sgemm` then takes
    /// `mul_mat(k, q)`, which it declines for a permuted view.
    #[must_use]
    pub fn with_packed_q(self) -> Self {
        match self {
            Self::Flash | Self::FlashAsStored => self,
            Self::MulMat {
                n_tokens,
                first_cell,
                ..
            } => Self::MulMat {
                n_tokens,
                first_cell,
                packed_q: true,
            },
        }
    }
}

impl FlashAttn {
    /// The setting [`Self::name`] spells. `argv::flash_attn` reads every
    /// spelling llama.cpp's flag takes.
    pub fn from_name(name: &str) -> Option<Self> {
        [Self::Auto, Self::On, Self::Off]
            .into_iter()
            .find(|f| f.name() == name)
    }

    /// llama.cpp's name for it (`llama_flash_attn_type_name`).
    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }

    /// Why this setting cannot run over a host store of `types`: the
    /// `mul_mat` graph is written for f32 K and V only.
    pub fn refusal(self, types: KvTypes) -> Option<String> {
        (self == Self::Off && types != KvTypes::same(KvDtype::F32)).then(|| {
            format!(
                "--flash-attn off over a {}/{} K/V cache: frink has llama.cpp's attention \
                 without flash attention for an f32 cache only. Add -ctk f32 -ctv f32, or \
                 drop the flag",
                types.k.name(),
                types.v.name()
            )
        })
    }

    /// The graph of a ubatch of `n_tokens` over a store of `types`.
    /// `forced_off` is a model llama.cpp turns flash attention off for
    /// (Grok, `llama_init_from_model`). Its f16 cache would take the
    /// `mul_mat` graph over f16, which frink does not have, and keeps
    /// the flash kernels (ADR 0009).
    ///
    /// # Panics
    /// On a pair [`Self::refusal`] names. Every front end asks that
    /// first.
    pub fn graph(self, forced_off: bool, types: KvTypes, n_tokens: usize) -> AttnGraph {
        if let Some(why) = self.refusal(types) {
            panic!("{why}");
        }
        if self == Self::Off || (forced_off && types == KvTypes::same(KvDtype::F32)) {
            AttnGraph::MulMat {
                n_tokens,
                first_cell: 0,
                packed_q: false,
            }
        } else {
            AttnGraph::Flash
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const F32: KvTypes = KvTypes::same(KvDtype::F32);
    const F16: KvTypes = KvTypes::same(KvDtype::F16);

    #[test]
    fn auto_and_on_are_flash_and_off_is_the_mul_mat_graph() {
        assert_eq!(FlashAttn::default(), FlashAttn::Auto);
        for fa in [FlashAttn::Auto, FlashAttn::On] {
            assert_eq!(fa.graph(false, F32, 6), AttnGraph::Flash);
            assert_eq!(fa.graph(false, F16, 6), AttnGraph::Flash);
        }
        let off = FlashAttn::Off.graph(false, F32, 6);
        assert_eq!(
            off,
            AttnGraph::MulMat {
                n_tokens: 6,
                first_cell: 0,
                packed_q: false,
            }
        );
    }

    /// Grok: `-fa on` is forced off too, as `llama_init_from_model` does.
    #[test]
    fn a_model_that_forces_it_off_takes_the_mul_mat_graph_over_f32() {
        for fa in [FlashAttn::Auto, FlashAttn::On, FlashAttn::Off] {
            assert_eq!(
                fa.graph(true, F32, 1),
                AttnGraph::MulMat {
                    n_tokens: 1,
                    first_cell: 0,
                    packed_q: false,
                }
            );
        }
        assert_eq!(FlashAttn::Auto.graph(true, F16, 1), AttnGraph::Flash);
    }

    #[test]
    fn off_over_any_other_cache_is_refused_by_name() {
        let mixed = KvTypes {
            k: KvDtype::F32,
            v: KvDtype::F16,
        };
        for types in [F16, KvTypes::same(KvDtype::Q8_0), mixed] {
            let why = FlashAttn::Off.refusal(types).expect("not f32/f32");
            assert!(why.contains("-ctk f32 -ctv f32"), "{why}");
            assert_eq!(FlashAttn::Auto.refusal(types), None);
        }
        assert_eq!(FlashAttn::Off.refusal(F32), None);
    }

    #[test]
    fn the_names_read_back() {
        for fa in [FlashAttn::Auto, FlashAttn::On, FlashAttn::Off] {
            assert_eq!(FlashAttn::from_name(fa.name()), Some(fa));
        }
        assert_eq!(FlashAttn::from_name("maybe"), None);
    }
}
