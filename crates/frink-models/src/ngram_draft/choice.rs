//! What `--spec-type`, `--spec-ngram-*` and `-md` ask for together, read
//! once for both front ends.

use crate::dflash::DFlashHead;
use crate::models::gemma4_assistant::GEMMA4_ASSISTANT_ARCH;

use super::{MapSizes, ModSizes, NgramKind, NgramParams, NgramSpec};

/// How a model drafts, as `--spec-type` names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftModelType {
    /// `draft-simple`, an autoregressive model.
    Simple,
    /// `draft-dflash`, a block draft with any head, or one held to the head
    /// that `draft-dflash2` or `draft-dspark` names.
    DFlash(Option<DFlashHead>),
    /// `draft-eagle3`, an EAGLE-3 draft.
    Eagle3,
    /// `draft-mtp`, the prediction head of the target's own file, or of
    /// the `-md` file when there is one.
    Mtp,
}

impl DraftModelType {
    /// The `--spec-type` that names it.
    pub fn flag(self) -> &'static str {
        match self {
            Self::Simple => "--spec-type draft-simple",
            Self::DFlash(None | Some(DFlashHead::DFlash)) => "--spec-type draft-dflash",
            Self::DFlash(Some(DFlashHead::DFlash2)) => "--spec-type draft-dflash2",
            Self::DFlash(Some(DFlashHead::DSpark)) => "--spec-type draft-dspark",
            Self::Eagle3 => "--spec-type draft-eagle3",
            Self::Mtp => "--spec-type draft-mtp",
        }
    }
}

/// What a `-md` file is (`common_speculative_types_from_gguf`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftFile {
    Model,
    DFlash(DFlashHead),
    Eagle3,
    /// A model whose last block is an MTP head.
    Mtp,
    /// Gemma 4's drafter ([`crate::models::gemma4_assistant`]).
    Gemma4Assistant,
}

impl DraftFile {
    pub fn of(file: &impl frink_gguf::TensorSource) -> Self {
        if crate::dflash::is_dflash_draft(file) {
            return Self::DFlash(DFlashHead::of(file));
        }
        if file.metadata_str("general.architecture") == Some(crate::eagle3::EAGLE3_ARCH) {
            return Self::Eagle3;
        }
        if file.metadata_str("general.architecture") == Some(GEMMA4_ASSISTANT_ARCH) {
            return Self::Gemma4Assistant;
        }
        let blocks = file
            .metadata_str("general.architecture")
            .and_then(|arch| file.metadata_u64(&format!("{arch}.block_count")))
            .unwrap_or(0);
        let head = format!("blk.{}.nextn.eh_proj.weight", blocks.saturating_sub(1));
        match file.find_tensor(&head) {
            Some(_) => Self::Mtp,
            None => Self::Model,
        }
    }
}

/// The drafters a command line names.
#[derive(Debug, Clone, Default)]
pub struct SpecChoice {
    pub ngram: Option<NgramSpec>,
    /// `None` leaves it to the `-md` file.
    pub model: Option<DraftModelType>,
}

impl SpecChoice {
    /// `types` is `--spec-type`'s list and `sizes` the `--spec-ngram-*`
    /// flags as `mod-n-max=32,...`. `None` when no type was named, which
    /// leaves the front end to its default.
    ///
    /// Refused: what would be accepted and do nothing. That is a type frink
    /// does not have, a size whose type is not asked for, a model type
    /// without a model (an MTP head is in the target's own file), and a
    /// model no type drafts with.
    pub fn parse(
        types: Option<&str>,
        sizes: Option<&str>,
        has_model: bool,
    ) -> Result<Option<Self>, String> {
        let Some(types) = types else {
            return match sizes {
                Some(sizes) => Err(format!(
                    "--spec-ngram-{} sizes a drafter that --spec-type does not name",
                    sizes.split('=').next().unwrap_or_default()
                )),
                None => Ok(None),
            };
        };
        let names: Vec<&str> = types.split(',').collect();
        let mut params = NgramParams::default();
        let mut model = None;
        for &name in &names {
            if let Ok(kind) = name.parse::<NgramKind>() {
                params.kinds.push(kind);
                continue;
            }
            let named = match name {
                "none" if names.len() == 1 => continue,
                "none" => return Err(format!("--spec-type {types} names none and a drafter")),
                "draft-simple" => DraftModelType::Simple,
                "draft-dflash" => DraftModelType::DFlash(None),
                "draft-dflash2" => DraftModelType::DFlash(Some(DFlashHead::DFlash2)),
                "draft-dspark" => DraftModelType::DFlash(Some(DFlashHead::DSpark)),
                "draft-eagle3" => DraftModelType::Eagle3,
                "draft-mtp" => DraftModelType::Mtp,
                other => {
                    return Err(format!(
                        "--spec-type {other} is not implemented: frink drafts with ngram-simple, \
                         ngram-map-k, ngram-map-k4v, ngram-mod, ngram-cache, draft-simple, \
                         draft-dflash, draft-dflash2, draft-dspark, draft-eagle3 and draft-mtp"
                    ))
                }
            };
            if model.replace(named).is_some_and(|before| before != named) {
                return Err(format!(
                    "--spec-type {types} names two kinds of draft model"
                ));
            }
        }
        let needs_file = model.is_some_and(|model| model != DraftModelType::Mtp);
        if has_model && model.is_none() || needs_file && !has_model {
            return Err(if has_model {
                format!(
                    "--spec-type {types} does not draft with a model, and -md names one it would \
                     ignore; drop -md, or add draft-simple, draft-dflash, draft-dflash2, \
                     draft-dspark, draft-eagle3 or draft-mtp"
                )
            } else {
                format!("--spec-type {types} drafts with a model, and none was given: add -md FILE")
            });
        }
        for size in sizes.into_iter().flat_map(|sizes| sizes.split(',')) {
            set_size(&mut params, size)?;
        }
        Ok(Some(SpecChoice {
            ngram: NgramSpec::new(params),
            model,
        }))
    }

    /// How the model at `path` drafts: by the type named, held to what the
    /// file is, or by the file when no type was.
    pub fn model_type(&self, path: &str, file: DraftFile) -> Result<DraftModelType, String> {
        match (self.model, file) {
            (None | Some(DraftModelType::Simple), DraftFile::Model) => Ok(DraftModelType::Simple),
            (None, DraftFile::DFlash(_)) => Ok(DraftModelType::DFlash(None)),
            (Some(DraftModelType::DFlash(asked)), DraftFile::DFlash(head)) => match asked {
                Some(asked) if asked != head => Err(format!(
                    "--spec-type draft-{} does not match {path}, a {} draft; use draft-{} or \
                     draft-dflash, which runs all of them",
                    asked.as_str().to_lowercase(),
                    head.as_str(),
                    head.as_str().to_lowercase()
                )),
                _ => Ok(DraftModelType::DFlash(asked)),
            },
            (None | Some(DraftModelType::Mtp), DraftFile::Mtp)
            | (Some(DraftModelType::Mtp), DraftFile::Gemma4Assistant) => Ok(DraftModelType::Mtp),
            (Some(DraftModelType::Eagle3), DraftFile::Eagle3) => Ok(DraftModelType::Eagle3),
            // `common_speculative_types_from_gguf` does not tell one either.
            (None | Some(DraftModelType::Simple), DraftFile::Eagle3) => Err(format!(
                "{path} is an EAGLE-3 draft, which llama.cpp does not pick from the file; add \
                 --spec-type draft-eagle3"
            )),
            (None | Some(DraftModelType::Simple), DraftFile::Gemma4Assistant) => Err(format!(
                "{path} is a Gemma 4 assistant, which llama.cpp does not pick from the file; add \
                 --spec-type draft-mtp"
            )),
            (Some(DraftModelType::Eagle3), _) => Err(format!(
                "--spec-type draft-eagle3 needs an EAGLE-3 draft (general.architecture \
                 \"eagle3\"), and {path} is not one"
            )),
            // A whole model that has a head too still drafts as a model.
            (Some(DraftModelType::Simple), DraftFile::Mtp) => Ok(DraftModelType::Simple),
            (Some(DraftModelType::Simple), DraftFile::DFlash(_)) => Err(format!(
                "--spec-type draft-simple names an autoregressive draft model, and {path} is a \
                 DFlash draft; use --spec-type draft-dflash or leave the type to the file"
            )),
            (Some(DraftModelType::DFlash(_)), _) => Err(format!(
                "--spec-type draft-dflash needs a DFlash draft (general.architecture \"dflash\"), \
                 and {path} is not one"
            )),
            (Some(DraftModelType::Mtp), _) => Err(format!(
                "--spec-type draft-mtp needs an MTP head (blk.N.nextn.eh_proj.weight in the last \
                 block) or a Gemma 4 assistant, and {path} has none; leave out -md to use the head of the model itself"
            )),
        }
    }
}

/// One `name=value`, held to `common/arg.cpp`'s range for it.
fn set_size(params: &mut NgramParams, size: &str) -> Result<(), String> {
    let unknown = || format!("{size:?} is not a size of an n-gram drafter, as mod-n-max=32 is");
    let (name, value) = size.split_once('=').ok_or_else(unknown)?;
    let value: usize = value.parse().map_err(|_| unknown())?;

    let map = |sizes: &mut MapSizes, field: &str| -> Option<std::ops::RangeInclusive<usize>> {
        match field {
            "size-n" => sizes.n = value,
            "size-m" => sizes.m = value,
            // Counted in 16 bits there.
            "min-hits" => {
                sizes.min_hits = u16::try_from(value).unwrap_or(u16::MAX);
                return Some(1..=u16::MAX.into());
            }
            _ => return None,
        }
        Some(1..=1024)
    };
    let modulo = |sizes: &mut ModSizes, field: &str| {
        match field {
            "n-match" => {
                sizes.n_match = value;
                return Some(1..=1024);
            }
            "n-min" => sizes.n_min = value,
            "n-max" => sizes.n_max = value,
            _ => return None,
        }
        Some(0..=1024)
    };
    let (kind, range) = if let Some(field) = name.strip_prefix("simple-") {
        (NgramKind::Simple, map(&mut params.simple, field))
    } else if let Some(field) = name.strip_prefix("map-k-") {
        (NgramKind::MapK, map(&mut params.map_k, field))
    } else if let Some(field) = name.strip_prefix("map-k4v-") {
        (NgramKind::MapK4v, map(&mut params.map_k4v, field))
    } else if let Some(field) = name.strip_prefix("mod-") {
        (NgramKind::Mod, modulo(&mut params.modulo, field))
    } else {
        return Err(unknown());
    };
    let range = range.ok_or_else(unknown)?;
    if !range.contains(&value) {
        return Err(format!(
            "--spec-ngram-{name} must be between {} and {}, got {value}",
            range.start(),
            range.end()
        ));
    }
    if !params.kinds.contains(&kind) {
        return Err(format!(
            "--spec-ngram-{name} sizes a drafter that --spec-type does not name: add {}",
            kind.as_str()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refusal(types: Option<&str>, sizes: Option<&str>, has_model: bool) -> String {
        SpecChoice::parse(types, sizes, has_model).unwrap_err()
    }

    /// Sabotage: in `set_size`, swap `sizes.n` and `sizes.m`; red.
    #[test]
    fn the_types_and_sizes_named_are_the_ones_that_draft() {
        assert!(SpecChoice::parse(None, None, true).unwrap().is_none());
        let off = SpecChoice::parse(Some("none"), None, false)
            .unwrap()
            .unwrap();
        assert!(off.ngram.is_none() && off.model.is_none());

        let all = "simple-size-n=4,simple-size-m=5,simple-min-hits=9,map-k-size-n=6,\
                   map-k-size-m=7,map-k4v-size-n=8,map-k4v-size-m=9,map-k4v-min-hits=2,\
                   mod-n-match=10,mod-n-min=0,mod-n-max=12";
        let types = "ngram-mod,draft-dflash,ngram-map-k4v,ngram-map-k,ngram-simple,ngram-mod";
        let choice = SpecChoice::parse(Some(types), Some(all), true)
            .unwrap()
            .unwrap();
        assert_eq!(choice.model, Some(DraftModelType::DFlash(None)));
        let ngram = choice.ngram.unwrap();
        let map = |n, m, min_hits| MapSizes { n, m, min_hits };
        assert_eq!(
            ngram.params,
            NgramParams {
                kinds: NgramKind::ALL[..4].to_vec(),
                simple: map(4, 5, 9),
                map_k: map(6, 7, 1),
                map_k4v: map(8, 9, 2),
                modulo: ModSizes {
                    n_match: 10,
                    n_min: 0,
                    n_max: 12
                },
            }
        );
        assert_eq!(ngram.n_max(), 12);
    }

    #[test]
    fn what_would_do_nothing_is_refused_by_name() {
        for (types, sizes, has_model, named) in [
            (
                Some("draft-lilicorr"),
                None,
                true,
                "draft-lilicorr is not implemented",
            ),
            (
                Some("ngram-mod,none"),
                None,
                false,
                "names none and a drafter",
            ),
            (Some("draft-simple,draft-dflash"), None, true, "two kinds"),
            (Some("draft-dspark,draft-dflash"), None, true, "two kinds"),
            (
                Some("ngram-mod"),
                None,
                true,
                "-md names one it would ignore",
            ),
            (Some("none"), None, true, "-md names one it would ignore"),
            (Some("ngram-mod,draft-simple"), None, false, "add -md FILE"),
            (None, Some("mod-n-max=3"), false, "--spec-ngram-mod-n-max"),
            (
                Some("ngram-simple"),
                Some("mod-n-max=3"),
                false,
                "add ngram-mod",
            ),
            (
                Some("ngram-mod"),
                Some("mod-n-max=1025"),
                false,
                "between 0 and 1024",
            ),
            (
                Some("ngram-mod"),
                Some("mod-n-match=0"),
                false,
                "between 1 and 1024",
            ),
            (
                Some("ngram-map-k"),
                Some("map-k-min-hits=0"),
                false,
                "between 1 and",
            ),
            (Some("ngram-map-k"), Some("map-k-n=4"), false, "not a size"),
            (Some("ngram-cache"), Some("cache"), false, "not a size"),
        ] {
            let why = refusal(types, sizes, has_model);
            assert!(why.contains(named), "{types:?} {sizes:?}: {why}");
        }
        let choice = |t| SpecChoice::parse(Some(t), None, true).unwrap().unwrap();
        let files = [
            DraftFile::Model,
            DraftFile::DFlash(DFlashHead::DSpark),
            DraftFile::Mtp,
            DraftFile::Eagle3,
        ];
        for (types, drafts) in [
            (
                "draft-simple",
                [
                    Some(DraftModelType::Simple),
                    None,
                    Some(DraftModelType::Simple),
                    None,
                ],
            ),
            (
                "draft-dflash",
                [None, Some(DraftModelType::DFlash(None)), None, None],
            ),
            (
                "draft-dspark",
                [
                    None,
                    Some(DraftModelType::DFlash(Some(DFlashHead::DSpark))),
                    None,
                    None,
                ],
            ),
            ("draft-dflash2", [None; 4]),
            ("draft-mtp", [None, None, Some(DraftModelType::Mtp), None]),
            (
                "draft-eagle3",
                [None, None, None, Some(DraftModelType::Eagle3)],
            ),
        ] {
            let got = files.map(|file| choice(types).model_type("x", file).ok());
            assert_eq!(got, drafts, "{types}");
        }
        let by_file = files.map(|file| SpecChoice::default().model_type("x", file).ok());
        let told = [
            Some(DraftModelType::Simple),
            Some(DraftModelType::DFlash(None)),
            Some(DraftModelType::Mtp),
            None,
        ];
        assert_eq!(by_file, told);
        let why = choice("draft-dflash2")
            .model_type("x", files[1])
            .unwrap_err();
        assert!(why.contains("use draft-dspark"), "{why}");
    }

    /// The head is in the target's file, so it needs no `-md`.
    #[test]
    fn a_head_drafts_with_or_without_a_file_of_its_own() {
        for has_model in [false, true] {
            let choice = SpecChoice::parse(Some("ngram-mod,draft-mtp"), None, has_model);
            let choice = choice.unwrap().unwrap();
            assert_eq!(choice.model, Some(DraftModelType::Mtp));
            assert!(choice.ngram.is_some());
        }
    }

    #[test]
    fn a_draft_file_is_told_by_its_last_block() {
        let of = |name: &str| {
            let dir = env!("CARGO_MANIFEST_DIR");
            let path = format!("{dir}/tests/fixtures/{name}_tiny.gguf");
            DraftFile::of(&frink_gguf::ShardedGguf::open(path).unwrap())
        };
        assert_eq!(of("qwen35"), DraftFile::Model);
        assert_eq!(of("qwen35_mtp"), DraftFile::Mtp);
        for (name, head) in [
            ("dflash1_draft", DFlashHead::DFlash),
            ("dflash2_draft", DFlashHead::DFlash2),
            ("dspark_bonus_draft", DFlashHead::DSpark),
        ] {
            assert_eq!(of(name), DraftFile::DFlash(head));
        }
        assert_eq!(of("eagle3_draft"), DraftFile::Eagle3);
    }
}
