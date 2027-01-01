//! What the server drafts with: `--spec-type`'s n-gram drafters, the
//! model's own MTP head (`draft-mtp`), and `--model-draft`, a second,
//! smaller checkpoint, as llama-server's `-md`. Given n-grams and a model, the n-gram drafters go first and the model drafts in the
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
//! the file as `frink run -md` picks it, and an EAGLE-3 one by
//! `--spec-type draft-eagle3`. They read the target's layer
//! inputs, and an MTP head the target's last hidden rows, so the loops
//! show each every position the target decodes, starting with the
//! prompt's (`frink_models::tapped_drafter`); a prefix-cache hit has none
//! to give, and the two are refused together. The model's own head is
//! loaded again with every model swapped in.
//!
//! Speculation runs on the private decode loop and in the continuous
//! batch, where every row's block is verified in one forward
//! (`crate::serving::batch` and its `speculate`). Where the server could
//! not honour the flag, it refuses at startup rather than accepting it
//! and serving without it. The paged store rolls a rejected draft back by rewinding its tables,
//! except under a sliding window, where that request decodes without
//! drafting. A recurrent target is served: its caches are checkpointed
//! before each verify batch and restored and replayed on a rejection.
//!
//! Qwen4 (`qwen4exp`) runs on an engine of its own and drafts with its MTP
//! head and the n-gram types, on that engine's loop
//! (`crate::generate::Drafted`). Without a flag it drafts nothing: a
//! rejection there costs a forward to replay. The other dedicated engines
//! are refused with every drafter.

use std::sync::Arc;

use anyhow::{anyhow, bail, Context};
use frink_models::dflash::{DFlashDraft, DFlashDrafter, DFlashHead};
use frink_models::eagle3::{Eagle3Draft, Eagle3Drafter, Eagle3Head};
use frink_models::mtp::{MtpDrafter, MtpHead};
use frink_models::ngram_draft::choice::{DraftFile, DraftModelType, SpecChoice};
use frink_models::ngram_draft::{NgramDrafter, NgramSpec};
use frink_models::rope_overrides::RopeOverrides;
use frink_models::tapped_drafter::TappedDrafter;
use frink_models::{Decoder, Qwen4expDrafter, Qwen4expEngine, Qwen4expHead};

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
    /// A DFlash, DFlash2 or DSpark block draft.
    DFlash(Arc<DFlashDraft>),
    Eagle3(Arc<Eagle3Draft>),
    /// An MTP head: the served model's own, or a `-md` file's.
    Mtp {
        head: Arc<MtpHead>,
        own: bool,
    },
    /// The same of a Qwen4, whose block runs on that engine.
    Qwen4expMtp {
        head: Arc<Qwen4expHead>,
        own: bool,
    },
}

impl DraftKind {
    /// Whether it is read from the served model's own file.
    fn own(&self) -> bool {
        matches!(
            self,
            Self::Mtp { own: true, .. } | Self::Qwen4expMtp { own: true, .. }
        )
    }
}

/// The served model, as a drafter is paired with it.
#[derive(Clone, Copy)]
pub(crate) enum DraftTarget<'a> {
    Decoder(&'a Decoder),
    Qwen4exp(&'a Qwen4expEngine),
    /// Any other engine, which no drafter serves.
    Dedicated,
}

impl<'a> DraftTarget<'a> {
    pub(crate) fn of(loaded: &'a LoadedModel) -> Self {
        match loaded {
            LoadedModel::Gguf(g) => Self::Decoder(&g.decoder),
            LoadedModel::Qwen4exp(m) => Self::Qwen4exp(&m.engine),
            _ => Self::Dedicated,
        }
    }

    /// The generic decoder, which the paged store serves too.
    pub(crate) fn decoder(self) -> Option<&'a Decoder> {
        match self {
            Self::Decoder(decoder) => Some(decoder),
            _ => None,
        }
    }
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

    /// One request's drafter that reads the target's stream, empty until
    /// it is shown the prompt. `None` for an autoregressive draft, or a
    /// target this draft was not checked against.
    pub(crate) fn tapped<T: std::ops::Deref<Target = Decoder>>(
        &self,
        target: T,
    ) -> Option<TappedDrafter<T>> {
        match &self.kind {
            DraftKind::Model(_) | DraftKind::Qwen4expMtp { .. } => None,
            DraftKind::DFlash(draft) => {
                let draft = Arc::clone(draft);
                DFlashDrafter::new(draft, target, self.max, self.p_min)
                    .ok()
                    .map(TappedDrafter::DFlash)
            }
            DraftKind::Eagle3(draft) => {
                let head = Eagle3Head::new(Arc::clone(draft), target).ok()?;
                let drafter = Eagle3Drafter::new(head, self.max, self.p_min);
                Some(TappedDrafter::Eagle3(drafter))
            }
            DraftKind::Mtp { head, .. } => {
                head.check_target(&target.config).ok()?;
                let drafter = MtpDrafter::new(Arc::clone(head), self.max, self.p_min);
                Some(TappedDrafter::Mtp(drafter))
            }
        }
    }

    /// One Qwen4 request's drafter, empty until it is shown the prompt.
    pub(crate) fn qwen4exp(&self) -> Option<Qwen4expDrafter> {
        match &self.kind {
            DraftKind::Qwen4expMtp { head, .. } => {
                Some(Qwen4expDrafter::new(Arc::clone(head), self.max, self.p_min))
            }
            _ => None,
        }
    }

    /// Whether this drafter can serve `target`. A DFlash draft must fit
    /// the target's widths, token table and layers, as must an EAGLE-3
    /// one, and an MTP head its width and vocabulary. A model draft needs
    /// the same vocabulary size, and its KV in host memory, where a
    /// rejected block can be rolled back: one warm-up proposal finds
    /// out, as `frink run -md` does, since a backend that keeps KV on
    /// the device leaves the host caches empty.
    pub(crate) fn check(&self, target: DraftTarget<'_>) -> anyhow::Result<()> {
        use frink_models::speculative::Drafter;
        let target = match (target, &self.kind) {
            (DraftTarget::Qwen4exp(engine), DraftKind::Qwen4expMtp { head, .. }) => {
                return Ok(head.check_target(engine)?)
            }
            (DraftTarget::Decoder(decoder), kind)
                if !matches!(kind, DraftKind::Qwen4expMtp { .. }) =>
            {
                decoder
            }
            (DraftTarget::Dedicated, _) => bail!("it runs on a dedicated engine"),
            _ => bail!("a Qwen4 drafts with a Qwen4's MTP head, and that head for no other model"),
        };
        let weights = match &self.kind {
            DraftKind::DFlash(draft) => {
                DFlashDrafter::new(Arc::clone(draft), target, 1, self.p_min)?;
                return Ok(());
            }
            DraftKind::Eagle3(draft) => return Ok(draft.check_target(target)?),
            DraftKind::Mtp { head, .. } => return Ok(head.check_target(&target.config)?),
            DraftKind::Qwen4expMtp { .. } => unreachable!("paired above"),
            DraftKind::Model(weights) => weights,
        };
        let target = &target.config;
        let mut drafter = frink_models::DraftModelSpeculator::from_weights(
            weights, target, self.max, self.p_min,
        )?;
        // For the KV alone: a request whose draft rows are unusable says so
        // itself, and token 0 is no request.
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
    let var = |name| std::env::var(name).ok();
    configure(
        Asked {
            path: var(DRAFT_ENV),
            max: var(DRAFT_MAX_ENV),
            p_min: var(DRAFT_P_MIN_ENV),
            types: var(SPEC_TYPE_ENV),
            sizes: var(SPEC_NGRAM_ENV),
        },
        var("FRINK_MODEL_PATH").as_deref(),
        DraftTarget::of(target),
        Deployment {
            paged_kv,
            prefix_cache,
        },
    )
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

/// The drafter for a model swapped in through `/admin/models/load`: the
/// one the server started with, held to the new model as it was to the
/// first, or the new model's own MTP head. A model it cannot serve refuses
/// the swap rather than being served without the speculation the server was
/// started for.
pub(crate) fn for_swap(
    draft: Option<&ServerDraft>,
    target: DraftTarget<'_>,
    id: &str,
    path: &str,
) -> anyhow::Result<Option<ServerDraft>> {
    let Some(draft) = draft else {
        return Ok(None);
    };
    let Some(model) = &draft.model else {
        if draft.ngram.is_some() && matches!(target, DraftTarget::Dedicated) {
            bail!("--spec-type drafts for the generic GGUF decoder and Qwen4, and '{id}' runs on another engine");
        }
        return Ok(Some(draft.clone()));
    };
    if !model.kind.own() {
        model
            .check(target)
            .with_context(|| format!("'{id}' cannot be served with this server's --model-draft"))?;
        return Ok(Some(draft.clone()));
    }
    let kind = own_head(Some(path), target).with_context(|| {
        format!("'{id}' cannot be served with this server's --spec-type draft-mtp")
    })?;
    Ok(Some(ServerDraft {
        model: Some(ModelDraft {
            kind,
            ..model.clone()
        }),
        ..draft.clone()
    }))
}

/// The MTP head in the served model's own file.
fn own_head(path: Option<&str>, target: DraftTarget<'_>) -> anyhow::Result<DraftKind> {
    let path = path.context(
        "--spec-type draft-mtp drafts with the MTP head of a model file, and the synthetic demo \
         has none",
    )?;
    Ok(match target {
        DraftTarget::Decoder(decoder) => DraftKind::Mtp {
            head: Arc::new(MtpHead::load(path, &decoder.config, &RopeOverrides::NONE)?),
            own: true,
        },
        DraftTarget::Qwen4exp(engine) => DraftKind::Qwen4expMtp {
            head: Arc::new(Qwen4expHead::load(path, engine)?),
            own: true,
        },
        DraftTarget::Dedicated => bail!("it runs on a dedicated engine"),
    })
}

/// Refuses, naming the conflict, every deployment that would accept
/// the flag and not draft: a model that runs on a dedicated engine
/// that no drafter serves, and for a drafter that reads the target's stream
/// the paged store and the prefix cache. Then loads and checks the drafter.
/// `target_path` is the file `target` was read from.
pub(crate) fn configure(
    asked: Asked,
    target_path: Option<&str>,
    target: DraftTarget<'_>,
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
    if (choice.ngram.is_some() || choice.model.is_some())
        && matches!(target, DraftTarget::Dedicated)
    {
        bail!(
            "--spec-type drafts for the generic GGUF decoder and Qwen4, and the loaded model runs \
             on another dedicated engine"
        );
    }
    let model = model_draft(asked, &choice, target_path, target, deployment)?;
    Ok((!said_nothing).then_some(ServerDraft {
        ngram: choice.ngram,
        model,
    }))
}

/// The half of [`configure`] that loads a model or a head.
fn model_draft(
    asked: Asked,
    choice: &SpecChoice,
    target_path: Option<&str>,
    target: DraftTarget<'_>,
    deployment: Deployment,
) -> anyhow::Result<Option<ModelDraft>> {
    let Asked {
        path, max, p_min, ..
    } = asked;
    if path.is_none() && choice.model.is_none() {
        return Ok(None);
    }
    if matches!(target, DraftTarget::Dedicated) {
        bail!(
            "--model-draft drafts for the generic GGUF decoder and Qwen4, and the loaded model \
             runs on another dedicated engine"
        );
    }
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
    let kind = match (&path, target) {
        (None, _) => {
            refuse_untapped("--spec-type draft-mtp", deployment)?;
            own_head(target_path, target)?
        }
        (Some(path), DraftTarget::Decoder(target)) => file_draft(path, choice, target, deployment)
            .with_context(|| format!("--model-draft {path}"))?,
        // The paged store and the prefix cache were refused with this
        // engine, whoever drafts.
        (Some(path), DraftTarget::Qwen4exp(target)) => {
            let head = Qwen4expHead::chosen(choice, Some(path), path, target)
                .map_err(|why| anyhow!(why))?
                .context("--model-draft names a model")?;
            DraftKind::Qwen4expMtp {
                head: Arc::new(head),
                own: false,
            }
        }
        (_, DraftTarget::Dedicated) => unreachable!("refused above"),
    };
    let what = match &kind {
        DraftKind::Model(_) => "draft model",
        DraftKind::DFlash(draft) => match draft.config().head {
            DFlashHead::DFlash => "DFlash draft",
            DFlashHead::DFlash2 => "DFlash2 draft",
            DFlashHead::DSpark => "DSpark draft",
        },
        DraftKind::Eagle3(_) => "EAGLE-3 draft",
        DraftKind::Mtp { .. } | DraftKind::Qwen4expMtp { .. } => "MTP head",
    };
    let draft = ModelDraft { kind, max, p_min };
    draft.check(target)?;
    let from = path.as_deref().or(target_path).unwrap_or_default();
    tracing::info!("{what} {from}: up to {max} tokens per verification step");
    Ok(Some(draft))
}

/// What the `-md` file is, loaded.
fn file_draft(
    path: &str,
    choice: &SpecChoice,
    target: &Decoder,
    deployment: Deployment,
) -> anyhow::Result<DraftKind> {
    let file = frink_gguf::ShardedGguf::open(path)?;
    let model_type = choice
        .model_type(path, DraftFile::of(&file))
        .map_err(|why| anyhow!(why))?;
    Ok(match model_type {
        DraftModelType::Simple => {
            DraftKind::Model(frink_models::draft_model::load(path, &target.config)?)
        }
        DraftModelType::DFlash(_) => {
            refuse_untapped("a DFlash --model-draft", deployment)?;
            let draft = DFlashDraft::load(&frink_gguf::GgufFile::open(path)?)?;
            DraftKind::DFlash(Arc::new(draft.with_flash_attn(target.config.flash_attn)))
        }
        DraftModelType::Eagle3 => {
            refuse_untapped("an EAGLE-3 --model-draft", deployment)?;
            let draft = Eagle3Draft::load(path)?.with_flash_attn(target.config.flash_attn);
            DraftKind::Eagle3(Arc::new(draft))
        }
        DraftModelType::Mtp => {
            refuse_untapped("an MTP --model-draft", deployment)?;
            DraftKind::Mtp {
                head: Arc::new(MtpHead::load(path, &target.config, &RopeOverrides::NONE)?),
                own: false,
            }
        }
    })
}

/// A drafter that reads the target's stream needs every position decoded
/// here, on contiguous KV, where the stream is tapped: a restored prefix
/// brings K/V without it.
fn refuse_untapped(what: &str, deployment: Deployment) -> anyhow::Result<()> {
    if deployment.paged_kv {
        bail!(
            "{what} reads the target's layers, which the paged KV store's forwards do not hand \
             out yet. Unset FRINK_PAGED_KV_BLOCKS, or use an autoregressive draft"
        );
    }
    if deployment.prefix_cache {
        bail!(
            "{what} reads the target's layers at every prompt position, and a prefix-cache hit \
             restores K/V without them. Unset FRINK_PREFIX_CACHE_ENTRIES, or use an \
             autoregressive draft"
        );
    }
    Ok(())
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
        target: DraftTarget<'_>,
        paged: bool,
    ) -> String {
        configure(
            Asked {
                path: Some("/no/such/draft.gguf".into()),
                max: max.map(str::to_string),
                p_min: p_min.map(str::to_string),
                ..Asked::default()
            },
            None,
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
            None,
            DraftTarget::Decoder(&t),
            Deployment {
                paged_kv: true,
                prefix_cache: true
            }
        )
        .unwrap()
        .is_none());
        // Continuous batching speculates: what fails is the missing file.
        assert!(
            refusal(None, None, DraftTarget::Decoder(&t), false).contains("/no/such/draft.gguf")
        );
        // The paged store speculates: what fails is the missing file.
        assert!(refusal(None, None, DraftTarget::Decoder(&t), true).contains("/no/such/draft.gguf"));
        assert!(refusal(None, None, DraftTarget::Dedicated, false).contains("dedicated engine"));
        assert!(refusal(Some("0"), None, DraftTarget::Decoder(&t), false).contains("--draft-max"));
        assert!(
            refusal(None, Some("1.5"), DraftTarget::Decoder(&t), false).contains("--draft-p-min")
        );
        assert!(
            refusal(None, None, DraftTarget::Decoder(&t), false).contains("/no/such/draft.gguf")
        );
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
                None,
                DraftTarget::Decoder(&t),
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
        assert!(draft.tapped(&t).is_some());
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
            None,
            DraftTarget::Decoder(&t),
            Deployment::default(),
        )
        .expect("loads")
        .is_some());

        // An EAGLE-3 draft is held to the same, once its type is named.
        let eagle3 = |types: Option<&str>, deployment| {
            let asked = Asked {
                path: Some(fixture("eagle3_draft")),
                types: types.map(str::to_string),
                ..Asked::default()
            };
            configure(asked, None, DraftTarget::Decoder(&t), deployment)
        };
        let named = Some("draft-eagle3");
        let loaded = eagle3(named, Deployment::default()).unwrap().unwrap();
        assert!(loaded.model.unwrap().tapped(&t).is_some());
        let cached = Deployment {
            prefix_cache: true,
            ..Deployment::default()
        };
        for (types, deployment, why) in [
            (None, Deployment::default(), "--spec-type draft-eagle3"),
            (named, cached, "FRINK_PREFIX_CACHE_ENTRIES"),
        ] {
            let refused = eagle3(types, deployment).err().expect("refused");
            let refused = format!("{refused:#}");
            assert!(refused.contains(why), "{refused}");
        }

        // A DSpark draft without a confidence head cannot honour a
        // probability, and says so at startup.
        let dspark = |p_min: Option<&str>| {
            let asked = Asked {
                path: Some(fixture("dspark_bonus_draft")),
                types: Some("draft-dspark".into()),
                p_min: p_min.map(str::to_string),
                ..Asked::default()
            };
            configure(asked, None, DraftTarget::Decoder(&t), Deployment::default())
        };
        assert!(dspark(None)
            .unwrap()
            .unwrap()
            .model
            .unwrap()
            .tapped(&t)
            .is_some());
        let refused = format!("{:#}", dspark(Some("0.5")).err().expect("refused"));
        assert!(refused.contains("no confidence head"), "{refused}");

        // A target of another width is refused, at startup and on a swap.
        let other = target();
        assert!(format!(
            "{:#}",
            draft.check(DraftTarget::Decoder(&other)).unwrap_err()
        )
        .contains("does not fit"));
        assert!(format!(
            "{:#}",
            for_swap(Some(&server), DraftTarget::Decoder(&other), "m", "m.gguf")
                .err()
                .expect("refused")
        )
        .contains("'m'"));
    }

    /// The model's own head follows the model: a swap loads the new file's,
    /// and refuses a file without one. Beside a store that hides the
    /// target's stream it is refused, as is the synthetic demo.
    #[test]
    fn the_models_own_head_is_loaded_with_every_model() {
        let configured = |name: &str, path: Option<&str>, deployment| {
            let asked = Asked {
                types: Some("draft-mtp".into()),
                ..Asked::default()
            };
            configure(
                asked,
                path,
                DraftTarget::Decoder(&fixture_decoder(name)),
                deployment,
            )
        };
        let refusal = |name: &str, path: Option<&str>, deployment| {
            let refused = configured(name, path, deployment).err().expect("refused");
            format!("{refused:#}")
        };
        let none = Deployment::default();
        let first = fixture("glm4moe_mtp");
        let server = configured("glm4moe_mtp", Some(&first), none)
            .unwrap()
            .unwrap();
        let head = |draft: &ServerDraft| match &draft.model.as_ref().unwrap().kind {
            DraftKind::Mtp { head, own: true } => Arc::clone(head),
            _ => panic!("not the model's own head"),
        };

        let (next, path) = (fixture_decoder("qwen35_mtp"), fixture("qwen35_mtp"));
        let swapped = for_swap(Some(&server), DraftTarget::Decoder(&next), "m", &path)
            .unwrap()
            .unwrap();
        assert!(!Arc::ptr_eq(&head(&server), &head(&swapped)));
        assert!(swapped.model.unwrap().tapped(&next).is_some());

        let (bare, path) = (fixture_decoder("qwen35"), fixture("qwen35"));
        let refused = for_swap(Some(&server), DraftTarget::Decoder(&bare), "m", &path)
            .err()
            .expect("refused");
        let refused = format!("{refused:#}");
        assert!(
            refused.contains("'m'") && refused.contains("no MTP block"),
            "{refused}"
        );

        assert!(refusal("qwen35", Some(&path), none).contains("no MTP block"));
        assert!(refusal("glm4moe_mtp", None, none).contains("synthetic"));
        let paged = Deployment {
            paged_kv: true,
            ..none
        };
        assert!(refusal("glm4moe_mtp", Some(&first), paged).contains("FRINK_PAGED_KV_BLOCKS"));
        let cached = Deployment {
            prefix_cache: true,
            ..none
        };
        let refused = refusal("glm4moe_mtp", Some(&first), cached);
        assert!(refused.contains("FRINK_PREFIX_CACHE_ENTRIES"), "{refused}");
    }

    /// A drafter whose vocabulary differs from the target's cannot
    /// serve it, and one that matches can.
    #[test]
    fn check_holds_the_drafter_to_the_target() {
        // About a KV cache in host memory; Metal attention keeps it on the device.
        let _host = frink_core::weight_matrix::HostScope::new();
        let t = target();
        let draft = ModelDraft {
            kind: DraftKind::Model(frink_models::DraftWeights::new(
                frink_models::Decoder::new_random_small(t.config.clone(), 2, 256),
            )),
            max: 4,
            p_min: 0.0,
        };
        draft
            .check(DraftTarget::Decoder(&t))
            .expect("same vocabulary, host KV");
        let mut other_cfg = t.config.clone();
        other_cfg.vocab_size = 512;
        let other = Decoder::new_random_small(other_cfg, 2, 512);
        assert!(format!(
            "{:#}",
            draft.check(DraftTarget::Decoder(&other)).unwrap_err()
        )
        .contains("vocabulary"));

        let draft = ServerDraft::from(draft);
        // The same rule on a model swap, and a swap with no drafter
        // configured is never refused.
        for_swap(Some(&draft), DraftTarget::Decoder(&t), "m", "m.gguf").expect("matching swap");
        let swap = format!(
            "{:#}",
            for_swap(Some(&draft), DraftTarget::Decoder(&other), "m", "m.gguf")
                .err()
                .expect("refused")
        );
        assert!(
            swap.contains("'m'") && swap.contains("vocabulary"),
            "{swap}"
        );
        assert!(format!(
            "{:#}",
            for_swap(Some(&draft), DraftTarget::Dedicated, "m", "m.gguf")
                .err()
                .expect("refused")
        )
        .contains("dedicated engine"));
        for_swap(None, DraftTarget::Dedicated, "m", "m.gguf").expect("no drafter, no refusal");
    }
}
