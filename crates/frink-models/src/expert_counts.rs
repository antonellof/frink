//! The expert counts every architecture's file declares, read and
//! checked the way llama.cpp's COMMON loader does before any
//! architecture's own hyper-parameters are read.
//!
//! `llama-model.cpp:1412-1417` reads four keys OPTIONAL into zeroed
//! slots for every architecture:
//!
//! ```text
//! ml.get_key(LLM_KV_EXPERT_COUNT,            hparams.n_expert,        false);
//! ml.get_key_or_arr(LLM_KV_EXPERT_USED_COUNT, hparams.n_expert_used_arr, hparams.n_layer_all, false);
//! ml.get_key(LLM_KV_EXPERT_GROUP_COUNT,      hparams.n_expert_groups, false);
//! ml.get_key(LLM_KV_EXPERT_GROUP_USED_COUNT, hparams.n_group_used,    false);
//! ```
//!
//! and `:1440-1456` then asserts, again for every architecture, on the
//! maximum used count over the layers (`n_expert_used_max()`,
//! `llama-hparams.cpp:90-97`):
//!
//! ```text
//! GGML_ASSERT(hparams.n_expert <= LLAMA_MAX_EXPERTS);
//! GGML_ASSERT(n_expert_used_max <= hparams.n_expert);
//! if (hparams.n_expert > 0) {
//!     GGML_ASSERT(n_expert_used_max > 0);
//!     GGML_ASSERT(hparams.n_expert_groups < hparams.n_expert);
//!     if (hparams.n_expert_groups > 1) {
//!         GGML_ASSERT(hparams.n_expert % hparams.n_expert_groups == 0);
//!         GGML_ASSERT(hparams.n_group_used > 0);
//!         GGML_ASSERT(hparams.n_group_used < hparams.n_expert_groups);
//!     }
//! } else {
//!     GGML_ASSERT(n_expert_used_max == 0);
//!     GGML_ASSERT(hparams.n_expert_groups == 0);
//! }
//! ```
//!
//! A file that fails one never loads in libllama. Before #655 frink
//! served such a file anyway: the shared loader defaulted a missing
//! `expert_used_count` to 2, the GLM-5.2 loader to 8 and the MLA loader
//! to 6, so a MoE file routed to a width nobody declared. Every GGUF
//! loader now reads the four keys here and nowhere else, so there is one
//! reading of them and no default to drift (ADR 0002).

use frink_gguf::TensorSource;

use crate::loader::LoadError;

/// `LLAMA_MAX_EXPERTS`, `llama-hparams.h:12` at the pin.
pub const LLAMA_MAX_EXPERTS: u64 = 1024;

/// The four common expert keys of one file, after llama.cpp's asserts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertCounts {
    /// `expert_count`, 0 when absent.
    pub n_expert: u64,
    /// `expert_used_count` per layer of `block_count` (MTP blocks
    /// included, `n_layer_all`), all 0 when absent.
    pub used_per_layer: Vec<u64>,
    /// `expert_group_count`, 0 when absent.
    pub n_expert_groups: u64,
    /// `expert_group_used_count`, 0 when absent.
    pub n_group_used: u64,
}

impl ExpertCounts {
    /// `n_expert_used_max()`, `llama-hparams.cpp:90-97`.
    pub fn used_max(&self) -> u64 {
        self.used_per_layer.iter().copied().max().unwrap_or(0)
    }

    /// The one top-k a frink engine carries for the whole model. A file
    /// whose `expert_used_count` array varies by layer is refused: every
    /// frink MoE layer routes to one width, so it would route each layer
    /// to the first entry and answer something else.
    pub fn uniform_used(&self, arch: &str) -> Result<u64, LoadError> {
        let first = self.used_per_layer.first().copied().unwrap_or(0);
        if self.used_per_layer.iter().any(|v| *v != first) {
            return Err(LoadError::UnsupportedFeature(
                format!("{arch}.expert_used_count"),
                format!(
                    "a PER-LAYER expert count ({:?}). llama.cpp reads this key with \
                     `get_key_or_arr` for every architecture (llama-model.cpp:1415) and routes \
                     layer `il` to `n_expert_used_arr[il]` experts; frink carries one top-k for \
                     the model, so it would route every layer to {first} and answer something \
                     else. conversion/nemotron.py:574 writes the array for Nemotron-H Puzzle",
                    self.used_per_layer
                ),
            ));
        }
        Ok(first)
    }
}

/// One optional scalar count, 0 when absent (`get_key(.., false)`).
fn optional_count(file: &impl TensorSource, key: &str) -> Result<u64, LoadError> {
    match file.metadata(key) {
        None => Ok(0),
        Some(v) => v.as_u64().ok_or_else(|| {
            LoadError::UnsupportedFeature(
                key.to_string(),
                format!("not an unsigned integer: {v:?}; llama.cpp throws on its type too"),
            )
        }),
    }
}

/// Reads `arch`'s four expert keys and refuses by name a file any of
/// `llama-model.cpp:1443-1455` aborts on. `n_layer_all` is
/// `block_count` with any MTP blocks, the length llama.cpp checks an
/// `expert_used_count` array against.
pub fn read_expert_counts(
    file: &impl TensorSource,
    arch: &str,
    n_layer_all: usize,
) -> Result<ExpertCounts, LoadError> {
    let key = |suffix: &str| format!("{arch}.{suffix}");
    let mut counts = ExpertCounts {
        n_expert: optional_count(file, &key("expert_count"))?,
        used_per_layer: crate::layer_shapes::read_u64_per_layer(
            file,
            &key("expert_used_count"),
            n_layer_all,
        )?
        .unwrap_or_else(|| vec![0; n_layer_all]),
        n_expert_groups: optional_count(file, &key("expert_group_count"))?,
        n_group_used: optional_count(file, &key("expert_group_used_count"))?,
    };
    // `llama-model.cpp:1419-1424`: these two treat one expert as none.
    if matches!(arch, "hunyuan-dense" | "hunyuan_vl") && counts.n_expert <= 1 {
        counts.n_expert = 0;
        counts.used_per_layer.iter_mut().for_each(|v| *v = 0);
    }
    check(&counts, arch)?;
    Ok(counts)
}

/// `llama-model.cpp:1443-1455`, in upstream's order.
fn check(c: &ExpertCounts, arch: &str) -> Result<(), LoadError> {
    let used_max = c.used_max();
    let n_expert = c.n_expert;
    let groups = c.n_expert_groups;
    let refuse = |suffix: &str, value: u64, why: String| {
        Err(LoadError::ImplausibleHparam(
            format!("{arch}.{suffix}"),
            value,
            format!("{why} (an absent key is 0; llama.cpp aborts on this file too)"),
        ))
    };
    if n_expert > LLAMA_MAX_EXPERTS {
        return refuse(
            "expert_count",
            n_expert,
            format!(
                "above LLAMA_MAX_EXPERTS ({LLAMA_MAX_EXPERTS}, llama-hparams.h:12), which \
                 llama-model.cpp:1443 asserts"
            ),
        );
    }
    if used_max > n_expert {
        return refuse(
            "expert_used_count",
            used_max,
            format!(
                "routes to more experts than `{arch}.expert_count` ({n_expert}) declares; \
                 llama-model.cpp:1444 asserts the used count at most the expert count"
            ),
        );
    }
    if n_expert > 0 {
        if used_max == 0 {
            return refuse(
                "expert_used_count",
                0,
                format!(
                    "routes to no expert on a file with {n_expert} experts; \
                     llama-model.cpp:1446 asserts the used count positive wherever there are \
                     experts"
                ),
            );
        }
        if groups >= n_expert {
            return refuse(
                "expert_group_count",
                groups,
                format!(
                    "is not below `{arch}.expert_count` ({n_expert}); llama-model.cpp:1447 \
                     asserts it is"
                ),
            );
        }
        if groups > 1 {
            if !n_expert.is_multiple_of(groups) {
                return refuse(
                    "expert_group_count",
                    groups,
                    format!(
                        "does not divide `{arch}.expert_count` ({n_expert}); \
                         llama-model.cpp:1449 asserts it does"
                    ),
                );
            }
            if c.n_group_used == 0 {
                return refuse(
                    "expert_group_used_count",
                    0,
                    format!(
                        "keeps no group of the {groups} `{arch}.expert_group_count` declares; \
                         llama-model.cpp:1450 asserts it positive"
                    ),
                );
            }
            if c.n_group_used >= groups {
                return refuse(
                    "expert_group_used_count",
                    c.n_group_used,
                    format!(
                        "is not below `{arch}.expert_group_count` ({groups}); \
                         llama-model.cpp:1451 asserts it is"
                    ),
                );
            }
        }
    } else if groups != 0 {
        // `:1454`'s `n_expert_used_max == 0` is already `:1444` here,
        // which fired above, so only `:1455` can still fail.
        return refuse(
            "expert_group_count",
            groups,
            format!(
                "groups experts on a file whose `{arch}.expert_count` is 0; \
                 llama-model.cpp:1455 asserts no groups without experts"
            ),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;
    use frink_gguf::GgufValue;

    const LAYERS: usize = 3;

    /// An `expert_used_count` array, one entry per layer.
    fn u32s(values: &[u32]) -> GgufValue {
        GgufValue::Array(values.iter().map(|v| GgufValue::U32(*v)).collect())
    }

    /// A file with these `arch.<suffix>` keys and nothing else.
    fn file(arch: &str, keys: &[(&str, GgufValue)]) -> StubSource {
        keys.iter()
            .fold(StubSource::with_tensors(&[]), |src, (k, v)| {
                src.with_key(&format!("{arch}.{k}"), v.clone())
            })
    }

    fn read(keys: &[(&str, GgufValue)]) -> Result<ExpertCounts, LoadError> {
        read_expert_counts(&file("qwen3moe", keys), "qwen3moe", LAYERS)
    }

    /// The refusal names `key` and `line`.
    fn assert_refused(keys: &[(&str, GgufValue)], key: &str, line: &str) {
        match read(keys) {
            Err(e @ LoadError::ImplausibleHparam(..)) => {
                let msg = e.to_string();
                assert!(msg.contains(&format!("'qwen3moe.{key}'")), "{msg}");
                assert!(msg.contains(line), "{msg}");
            }
            other => panic!("expected `{key}` refused at {line}, got {other:?}"),
        }
    }

    use GgufValue::U32;

    /// The case #655 was filed for: the shared loader routed such a file
    /// top-2, GLM-5.2's top-8 and the MLA engine's top-6, where libllama
    /// aborts.
    #[test]
    fn a_moe_file_without_a_used_count_is_refused_not_defaulted() {
        assert_refused(
            &[("expert_count", U32(4))],
            "expert_used_count",
            "llama-model.cpp:1446",
        );
        assert_refused(
            &[("expert_count", U32(4)), ("expert_used_count", U32(0))],
            "expert_used_count",
            "llama-model.cpp:1446",
        );
        assert_refused(
            &[
                ("expert_count", U32(4)),
                ("expert_used_count", u32s(&[0; LAYERS])),
            ],
            "expert_used_count",
            "llama-model.cpp:1446",
        );
    }

    #[test]
    fn more_experts_than_llama_max_experts_is_refused() {
        assert_refused(
            &[("expert_count", U32(1025)), ("expert_used_count", U32(2))],
            "expert_count",
            "llama-model.cpp:1443",
        );
        // 1024 itself loads.
        assert!(read(&[("expert_count", U32(1024)), ("expert_used_count", U32(2))]).is_ok());
    }

    /// The maximum over the layers, so one wide layer is enough.
    #[test]
    fn a_used_count_above_the_expert_count_is_refused_on_any_layer() {
        assert_refused(
            &[("expert_count", U32(4)), ("expert_used_count", U32(5))],
            "expert_used_count",
            "llama-model.cpp:1444",
        );
        assert_refused(
            &[
                ("expert_count", U32(4)),
                ("expert_used_count", u32s(&[2, 5, 2])),
            ],
            "expert_used_count",
            "llama-model.cpp:1444",
        );
    }

    #[test]
    fn expert_groups_upstream_asserts_on_are_refused() {
        let moe = |extra: &[(&'static str, GgufValue)]| {
            let mut keys = vec![("expert_count", U32(4)), ("expert_used_count", U32(2))];
            keys.extend_from_slice(extra);
            keys
        };
        assert_refused(
            &moe(&[("expert_group_count", U32(4))]),
            "expert_group_count",
            "llama-model.cpp:1447",
        );
        assert_refused(
            &moe(&[
                ("expert_group_count", U32(3)),
                ("expert_group_used_count", U32(1)),
            ]),
            "expert_group_count",
            "llama-model.cpp:1449",
        );
        assert_refused(
            &moe(&[("expert_group_count", U32(2))]),
            "expert_group_used_count",
            "llama-model.cpp:1450",
        );
        assert_refused(
            &moe(&[
                ("expert_group_count", U32(2)),
                ("expert_group_used_count", U32(2)),
            ]),
            "expert_group_used_count",
            "llama-model.cpp:1451",
        );
        // One group is no grouping; upstream checks nothing more.
        assert!(read(&moe(&[("expert_group_count", U32(1))])).is_ok());
        assert!(read(&moe(&[
            ("expert_group_count", U32(2)),
            ("expert_group_used_count", U32(1))
        ]))
        .is_ok());
    }

    #[test]
    fn a_dense_file_declaring_routing_is_refused() {
        // `:1444` before `:1454`, which says the same of a 0 count.
        assert_refused(
            &[("expert_used_count", U32(2))],
            "expert_used_count",
            "llama-model.cpp:1444",
        );
        assert_refused(
            &[("expert_count", U32(0)), ("expert_group_count", U32(2))],
            "expert_group_count",
            "llama-model.cpp:1455",
        );
        assert_eq!(
            read(&[]).expect("a dense file loads"),
            ExpertCounts {
                n_expert: 0,
                used_per_layer: vec![0; LAYERS],
                n_expert_groups: 0,
                n_group_used: 0
            }
        );
    }

    /// `llama-model.cpp:1419-1424` zeroes a one-expert Hunyuan dense
    /// file before the asserts, so its used count is not "without
    /// experts"; any other architecture keeps the expert.
    #[test]
    fn a_one_expert_hunyuan_dense_file_is_dense() {
        let keys = [("expert_count", U32(1)), ("expert_used_count", U32(1))];
        let got = read_expert_counts(&file("hunyuan-dense", &keys), "hunyuan-dense", LAYERS)
            .expect("loads upstream");
        assert_eq!((got.n_expert, got.used_max()), (0, 0));
        assert_eq!(read(&keys).expect("loads").n_expert, 1);
    }

    #[test]
    fn a_per_layer_used_count_is_one_width_only_when_uniform() {
        let base = |used: GgufValue| read(&[("expert_count", U32(4)), ("expert_used_count", used)]);
        assert_eq!(
            base(u32s(&[2; LAYERS]))
                .unwrap()
                .uniform_used("qwen3moe")
                .unwrap(),
            2
        );
        let err = base(u32s(&[2, 1, 2]))
            .unwrap()
            .uniform_used("qwen3moe")
            .unwrap_err()
            .to_string();
        assert!(err.contains("PER-LAYER"), "{err}");
    }
}
