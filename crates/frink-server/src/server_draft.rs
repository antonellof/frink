//! What the server drafts with: `--spec-type`'s n-gram drafters, and
//! `--model-draft`, a second, smaller checkpoint, as llama-server's `-md`.
//! Given both, the n-gram drafters go first and the model drafts in the
//! rounds they have nothing for. Given neither, a request drafts by prompt
//! lookup.
//!
//! The model's
//! weights are loaded once and shared ([`frink_models::DraftWeights`]),
//! and every request gets a [`frink_models::DraftModelSpeculator`] with
//! KV of its own. The server verifies a draft by agreement: a drafted
//! token is kept only when it is the token the target's own sampler
//! draws there (`crate::sampling_loop`). So the output is the output
//! without a drafter, whatever the drafter proposes, and a good drafter
//! only saves forward passes.
//!
//! A DFlash draft (llama.cpp's `dflash` architecture) is picked from
//! the file as `frink run -md` picks it. It reads the target's layer
//! inputs, so the private loop feeds it the features of every position
//! it commits, starting with the prompt's; a prefix-cache hit has none
//! to give, and the two are refused together.
//!
//! Speculation runs on the private decode loop and in the continuous
//! batch, where every row's block is verified in one forward
//! (`crate::serving::batch` and its `speculate`). Where the server could
//! not honour the flag, it refuses at startup rather than accepting it
//! and serving without it. The paged store rolls a rejected draft back by rewinding its tables,
//! except under a sliding window, where that request decodes without
//! drafting. A recurrent target is served: its caches are checkpointed
//! before each verify batch and restored and replayed on a rejection.

use std::sync::Arc;

use anyhow::{anyhow, bail, Context};
use frink_models::ngram_draft::choice::SpecChoice;
use frink_models::ngram_draft::{NgramDrafter, NgramSpec};
use frink_models::Decoder;

use crate::model::LoadedModel;

/// The draft checkpoint's path (`--model-draft`, `-md`).
pub(crate) const DRAFT_ENV: &str = "FRINK_MODEL_DRAFT";
/// Tokens drafted per verification step (`--draft-max`).
pub(crate) const DRAFT_MAX_ENV: &str = "FRINK_DRAFT_MAX";
/// The drafter's own probability below which it stops a block
/// (`--draft-p-min`).
pub(crate) const DRAFT_P_MIN_ENV: &str = "FRINK_DRAFT_P_MIN";
/// The drafters to use (`--spec-type`), comma-separated.
pub(crate) const SPEC_TYPE_ENV: &str = "FRINK_SPEC_TYPE";
/// Their sizes, the `--spec-ngram-*` flags as `mod-n-max=32,...`.
pub(crate) const SPEC_NGRAM_ENV: &str = "FRINK_SPEC_NGRAM";
/// llama.cpp's defaults at the pin (`common_params_speculative_draft`),
/// which `frink run` uses too, so the two front ends draft alike.
pub(crate) const DEFAULT_DRAFT_MAX: usize = 3;
pub(crate) const DEFAULT_DRAFT_P_MIN: f32 = 0.0;

/// The weights a draft is made of.
#[derive(Clone)]
pub(crate) enum DraftKind {
    /// An autoregressive checkpoint of the target's family.
    Model(frink_models::DraftWeights),
    /// A DFlash / DFlash2 block draft.
    DFlash(Arc<frink_models::dflash::DFlashDraft>),
}

/// The drafters the server was told to use. One with neither is
/// `--spec-type none`.
#[derive(Clone, Default)]
pub(crate) struct ServerDraft {
    pub(crate) ngram: Option<NgramSpec>,
    pub(crate) model: Option<ModelDraft>,
}

impl ServerDraft {
    /// The longest block any of them drafts.
    pub(crate) fn max(&self) -> usize {
        let ngram = self.ngram.as_ref().map_or(0, NgramSpec::n_max);
        ngram.max(self.model.as_ref().map_or(0, |m| m.max))
    }

    /// One request's n-gram drafter.
    pub(crate) fn ngram(&self) -> Option<NgramDrafter> {
        self.ngram.as_ref().map(NgramSpec::drafter)
    }
}

/// A loaded draft model and how it drafts.
#[derive(Clone)]
pub(crate) struct ModelDraft {
    pub(crate) kind: DraftKind,
    pub(crate) max: usize,
    pub(crate) p_min: f32,
}

impl From<ModelDraft> for ServerDraft {
    fn from(model: ModelDraft) -> Self {
        ServerDraft {
            ngram: None,
            model: Some(model),
        }
    }
}

impl ModelDraft {
    /// One request's drafter, with KV of its own. `None` only for a
    /// target this drafter was not checked against ([`Self::check`]
    /// runs at startup and on every model swap, so a served model has
    /// always passed it).
    pub(crate) fn speculator(
        &self,
        target: &frink_models::ModelConfig,
    ) -> Option<frink_models::DraftModelSpeculator> {
        let DraftKind::Model(weights) = &self.kind else {
            return None;
        };
        frink_models::DraftModelSpeculator::from_weights(weights, target, self.max, self.p_min).ok()
    }

    /// One request's DFlash drafter, empty until the prompt's features
    /// reach it. `None` for an autoregressive draft, or a target this
    /// draft was not checked against.
    pub(crate) fn dflash<T: std::ops::Deref<Target = Decoder>>(
        &self,
        target: T,
    ) -> Option<frink_models::dflash::DFlashDrafter<T>> {
        let DraftKind::DFlash(draft) = &self.kind else {
            return None;
        };
        frink_models::dflash::DFlashDrafter::new(Arc::clone(draft), target, self.max, self.p_min)
            .ok()
    }

    /// Whether this drafter can serve `target`. A DFlash draft must fit
    /// the target's widths, token table and layers. A model draft needs
    /// the same vocabulary size, and its KV in host memory, where a
    /// rejected block can be rolled back: one warm-up proposal finds
    /// out, as `frink run -md` does, since a backend that keeps KV on
    /// the device leaves the host caches empty.
    pub(crate) fn check(&self, target: &Decoder) -> anyhow::Result<()> {
        use frink_models::speculative::Drafter;
        let weights = match &self.kind {
            DraftKind::DFlash(draft) => {
                frink_models::dflash::DFlashDrafter::new(Arc::clone(draft), target, 1, 0.0)?;
                return Ok(());
            }
            DraftKind::Model(weights) => weights,
        };
        let target = &target.config;
        let mut drafter = frink_models::DraftModelSpeculator::from_weights(
            weights, target, self.max, self.p_min,
        )?;
        let _ = drafter.propose(&[0], &[], 1);
        if !drafter.keeps_host_kv() {
            bail!(
                "--model-draft needs the draft model's KV cache in host memory, and this \
                 backend keeps it on the device, so the drafter cannot roll back the positions \
                 the target rejects. Start the server with --device cpu, or without \
                 --model-draft"
            );
        }
        Ok(())
    }
}

/// The drafters the environment names, loaded for `target`, or `None` when
/// it says nothing about drafting. See [`configure`].
pub(crate) fn from_env(
    target: &LoadedModel,
    paged_kv: bool,
    prefix_cache: bool,
) -> anyhow::Result<Option<ServerDraft>> {
    let target = generic_decoder(target);
    let var = |name| std::env::var(name).ok();
    configure(
        Asked {
            path: var(DRAFT_ENV),
            max: var(DRAFT_MAX_ENV),
            p_min: var(DRAFT_P_MIN_ENV),
            types: var(SPEC_TYPE_ENV),
            sizes: var(SPEC_NGRAM_ENV),
        },
        target,
        Deployment {
            paged_kv,
            prefix_cache,
        },
    )
}

/// The decoder a drafter is checked against: the generic GGUF one, or
/// `None` for a model on a dedicated engine, which no drafter serves.
pub(crate) fn generic_decoder(loaded: &LoadedModel) -> Option<&Decoder> {
    match loaded {
        LoadedModel::Gguf(g) => Some(&g.decoder),
        _ => None,
    }
}

/// What the flags, or their variables, say about drafting.
#[derive(Debug, Clone, Default)]
pub(crate) struct Asked {
    pub(crate) path: Option<String>,
    pub(crate) max: Option<String>,
    pub(crate) p_min: Option<String>,
    pub(crate) types: Option<String>,
    pub(crate) sizes: Option<String>,
}

/// The parts of the deployment a drafter can be refused for.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Deployment {
    pub(crate) paged_kv: bool,
    pub(crate) prefix_cache: bool,
}

/// A model swapped in through `/admin/models/load` is held to the
/// drafter the server started with, as the first model was: a model
/// it cannot serve refuses the swap rather than being served without
/// the speculation the server was started for.
pub(crate) fn check_swap(
    draft: Option<&ServerDraft>,
    target: Option<&Decoder>,
    id: &str,
) -> anyhow::Result<()> {
    let Some(draft) = draft else {
        return Ok(());
    };
    match (target, &draft.model) {
        (Some(target), Some(model)) => model
            .check(target)
            .with_context(|| format!("'{id}' cannot be served with this server's --model-draft")),
        (None, Some(_)) => bail!(
            "--model-draft drafts for the generic GGUF decoder, and '{id}' runs on a dedicated \
             engine"
        ),
        (None, None) if draft.ngram.is_some() => bail!(
            "--spec-type drafts for the generic GGUF decoder, and '{id}' runs on a dedicated \
             engine"
        ),
        (_, None) => Ok(()),
    }
}

/// Refuses, naming the conflict, every deployment that would accept
/// the flag and not draft: a model that runs on a dedicated engine
/// (`target` is `None`), and for a DFlash draft the paged store and the
/// prefix cache. Then loads and checks the drafter.
pub(crate) fn configure(
    asked: Asked,
    target: Option<&Decoder>,
    deployment: Deployment,
) -> anyhow::Result<Option<ServerDraft>> {
    let choice = SpecChoice::parse(
        asked.types.as_deref(),
        asked.sizes.as_deref(),
        asked.path.is_some(),
    )
    .map_err(|why| anyhow!(why))?;
    let said_nothing = choice.is_none() && asked.path.is_none();
    let choice = choice.unwrap_or_default();
    if choice.ngram.is_some() && target.is_none() {
        bail!(
            "--spec-type drafts for the generic GGUF decoder, and the loaded model runs on a \
             dedicated engine"
        );
    }
    let model = model_draft(asked, &choice, target, deployment)?;
    Ok((!said_nothing).then_some(ServerDraft {
        ngram: choice.ngram,
        model,
    }))
}

/// The `-md` half of [`configure`].
fn model_draft(
    asked: Asked,
    choice: &SpecChoice,
    target: Option<&Decoder>,
    deployment: Deployment,
) -> anyhow::Result<Option<ModelDraft>> {
    let Asked {
        path, max, p_min, ..
    } = asked;
    let Some(path) = path else {
        return Ok(None);
    };
    let Some(target) = target else {
        bail!(
            "--model-draft drafts for the generic GGUF decoder, and the loaded model runs on \
             a dedicated engine"
        );
    };
    let max = match max {
        Some(v) => v
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
            .with_context(|| {
                format!("{DRAFT_MAX_ENV} (--draft-max) must be at least 1, got {v:?}")
            })?,
        None => DEFAULT_DRAFT_MAX,
    };
    let p_min = match p_min {
        Some(v) => v
            .trim()
            .parse::<f32>()
            .ok()
            .filter(|p| (0.0..=1.0).contains(p))
            .with_context(|| {
                format!("{DRAFT_P_MIN_ENV} (--draft-p-min) must be between 0 and 1, got {v:?}")
            })?,
        None => DEFAULT_DRAFT_P_MIN,
    };
    let is_dflash = frink_gguf::GgufFile::open(&path)
        .map(|f| frink_models::dflash::is_dflash_draft(&f))
        .unwrap_or(false);
    choice
        .check_file(&path, is_dflash)
        .map_err(|why| anyhow!(why))?;
    let kind = if is_dflash {
        // A restored prefix brings K/V and no layer inputs, so the draft
        // would have nothing to read for the cached positions.
        // The target's layer inputs are tapped on contiguous KV only.
        if deployment.paged_kv {
            bail!(
                "a DFlash --model-draft reads the target's layer inputs, which the paged KV \
                 store's forwards do not tap yet. Unset FRINK_PAGED_KV_BLOCKS, or use an \
                 autoregressive draft"
            );
        }
        if deployment.prefix_cache {
            bail!(
                "a DFlash --model-draft reads the target's features at every prompt position, \
                 and a prefix-cache hit restores K/V without them. Unset \
                 FRINK_PREFIX_CACHE_ENTRIES, or use an autoregressive draft"
            );
        }
        let file =
            frink_gguf::GgufFile::open(&path).with_context(|| format!("--model-draft {path}"))?;
        DraftKind::DFlash(Arc::new(
            frink_models::dflash::DFlashDraft::load(&file)
                .with_context(|| format!("--model-draft {path}"))?
                .with_flash_attn(target.config.flash_attn),
        ))
    } else {
        DraftKind::Model(
            frink_models::draft_model::load(&path, &target.config)
                .with_context(|| format!("--model-draft {path}"))?,
        )
    };
    let draft = ModelDraft { kind, max, p_min };
    draft.check(target)?;
    tracing::info!(
        "{} {path}: up to {max} tokens per verification step",
        if is_dflash {
            "DFlash draft"
        } else {
            "draft model"
        }
    );
    Ok(Some(draft))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target() -> Decoder {
        let mut cfg = frink_models::config::test_dense_fixture();
        cfg.vocab_size = 256;
        Decoder::new_random_small(cfg, 2, 256)
    }

    fn refusal(
        max: Option<&str>,
        p_min: Option<&str>,
        target: Option<&Decoder>,
        paged: bool,
    ) -> String {
        configure(
            Asked {
                path: Some("/no/such/draft.gguf".into()),
                max: max.map(str::to_string),
                p_min: p_min.map(str::to_string),
                ..Asked::default()
            },
            target,
            Deployment {
                paged_kv: paged,
                prefix_cache: false,
            },
        )
        .err()
        .map(|e| format!("{e:#}"))
        .expect("refused")
    }

    /// No flag is no drafter. Every deployment that would accept the
    /// flag and not draft is refused naming why, and a bad number names
    /// its flag, before any file is opened.
    #[test]
    fn a_draft_the_server_cannot_honour_is_refused_at_startup() {
        let t = target();
        assert!(configure(
            Asked::default(),
            Some(&t),
            Deployment {
                paged_kv: true,
                prefix_cache: true
            }
        )
        .unwrap()
        .is_none());
        // Continuous batching speculates: what fails is the missing file.
        assert!(refusal(None, None, Some(&t), false).contains("/no/such/draft.gguf"));
        // The paged store speculates: what fails is the missing file.
        assert!(refusal(None, None, Some(&t), true).contains("/no/such/draft.gguf"));
        assert!(refusal(None, None, None, false).contains("dedicated engine"));
        assert!(refusal(Some("0"), None, Some(&t), false).contains("--draft-max"));
        assert!(refusal(None, Some("1.5"), Some(&t), false).contains("--draft-p-min"));
        assert!(refusal(None, None, Some(&t), false).contains("/no/such/draft.gguf"));
    }

    fn fixture(name: &str) -> String {
        format!(
            "{}/../frink-models/tests/fixtures/{name}_tiny.gguf",
            env!("CARGO_MANIFEST_DIR")
        )
    }

    fn fixture_decoder(name: &str) -> Decoder {
        let path = fixture(name);
        let file = frink_gguf::GgufFile::open(&path).expect("fixture opens");
        let mut cfg = frink_models::ModelConfig::from_gguf(&file).expect("fixture config");
        cfg.kv_types = frink_core::kv_store::KvDtype::F32.into();
        Decoder::from_gguf(&path, cfg).expect("fixture loads")
    }

    /// A DFlash draft is picked from the file, held to the target it
    /// reads, and refused beside the prefix cache, whose hits carry no
    /// layer inputs.
    #[test]
    fn a_dflash_draft_is_picked_from_the_file_and_held_to_its_target() {
        let t = fixture_decoder("dflash_target");
        let configured = |prefix_cache, paged_kv| {
            configure(
                Asked {
                    path: Some(fixture("dflash2_draft")),
                    max: Some("4".into()),
                    ..Asked::default()
                },
                Some(&t),
                Deployment {
                    prefix_cache,
                    paged_kv,
                },
            )
        };
        let server = configured(false, false)
            .expect("loads")
            .expect("configured");
        let draft = server.model.clone().expect("a model");
        assert!(matches!(draft.kind, DraftKind::DFlash(_)));
        assert!(draft.dflash(&t).is_some());
        assert!(draft.speculator(&t.config).is_none());
        let refused = format!("{:#}", configured(true, false).err().expect("refused"));
        assert!(refused.contains("FRINK_PREFIX_CACHE_ENTRIES"), "{refused}");
        let refused = format!("{:#}", configured(false, true).err().expect("refused"));
        assert!(refused.contains("FRINK_PAGED_KV_BLOCKS"), "{refused}");
        // The continuous batch taps the target for it.
        assert!(configure(
            Asked {
                path: Some(fixture("dflash2_draft")),
                ..Asked::default()
            },
            Some(&t),
            Deployment::default(),
        )
        .expect("loads")
        .is_some());

        // A target of another width is refused, at startup and on a swap.
        let other = target();
        assert!(format!("{:#}", draft.check(&other).unwrap_err()).contains("does not fit"));
        assert!(format!(
            "{:#}",
            check_swap(Some(&server), Some(&other), "m").unwrap_err()
        )
        .contains("'m'"));
    }

    /// A drafter whose vocabulary differs from the target's cannot
    /// serve it, and one that matches can.
    #[test]
    fn check_holds_the_drafter_to_the_target() {
        let t = target();
        let draft = ModelDraft {
            kind: DraftKind::Model(frink_models::DraftWeights::new(
                frink_models::Decoder::new_random_small(t.config.clone(), 2, 256),
            )),
            max: 4,
            p_min: 0.0,
        };
        draft.check(&t).expect("same vocabulary, host KV");
        let mut other_cfg = t.config.clone();
        other_cfg.vocab_size = 512;
        let other = Decoder::new_random_small(other_cfg, 2, 512);
        assert!(format!("{:#}", draft.check(&other).unwrap_err()).contains("vocabulary"));

        let draft = ServerDraft::from(draft);
        // The same rule on a model swap, and a swap with no drafter
        // configured is never refused.
        check_swap(Some(&draft), Some(&t), "m").expect("matching swap");
        let swap = format!(
            "{:#}",
            check_swap(Some(&draft), Some(&other), "m").unwrap_err()
        );
        assert!(
            swap.contains("'m'") && swap.contains("vocabulary"),
            "{swap}"
        );
        assert!(
            format!("{:#}", check_swap(Some(&draft), None, "m").unwrap_err())
                .contains("dedicated engine")
        );
        check_swap(None, None, "m").expect("no drafter, no refusal");
    }
}
