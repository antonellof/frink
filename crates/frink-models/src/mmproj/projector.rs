//! Which `clip.projector_type` this build encodes, and the refusal for
//! every other one.
//!
//! The strings are `PROJECTOR_TYPE_NAMES` in `tools/mtmd/mtmd-impl.h`
//! at the pin, in its order. `mtmd-model.cpp`'s `load_hparams` reads
//! `clip.projector_type`, falling back to `clip.vision.projector_type`
//! for a file with mixed modalities, and throws on a string not in the
//! table; `qwen2.5o` is renamed to `qwen2.5vl_merger` for the vision
//! tower. The served ones are [`SERVED`]: two by one tower
//! (`models/qwen2vl.cpp` builds both upstream), Qwen3-VL by its own
//! (`models/qwen3vl.cpp`), Gemma 3 and Idefics3 by SigLIP's
//! (`models/siglip.cpp`),
//! Pixtral by its own (`models/pixtral.cpp`) and `mlp` by LLaVA's
//! (`models/llava.cpp`), `internvl` by its own
//! (`models/internvl.cpp`) and `resampler` by MiniCPM-V's
//! (`models/minicpmv.cpp`), `muse-glimmer` and `muse-glimmer-1.5` by Muse
//! Glimmer's (`models/muse-glimmer.cpp`); `lightonocr`, which shares Pixtral's graph
//! upstream, and `ldp`, `ldpv2` and `adapter`, which share LLaVA's, are
//! other projectors and stay refused.
//! The other Gemma projectors (`gemma3nv`, `gemma4v`, ...) are other
//! graphs and stay refused. docs/plans/multimodal.md
//! says in which order the others are meant to follow. `qwen2.5o`
//! (Qwen2.5-Omni, whose file also carries an audio tower) stays refused
//! by its own string. Until then each
//! is refused with its own string, so a user reads which projector this
//! build lacks rather than a generic failure.

/// Every projector type the pin's libmtmd names
/// (`PROJECTOR_TYPE_NAMES`, `tools/mtmd/mtmd-impl.h`).
pub const UPSTREAM_PROJECTOR_TYPES: &[&str] = &[
    "mlp",
    "ldp",
    "ldpv2",
    "resampler",
    "adapter",
    "qwen2vl_merger",
    "qwen2.5vl_merger",
    "qwen3vl_merger",
    "ling3vl",
    "step3vl",
    "gemma3",
    "gemma3nv",
    "gemma3na",
    "gemma4v",
    "gemma4a",
    "gemma4uv",
    "gemma4ua",
    "phi4",
    "idefics3",
    "pixtral",
    "ultravox",
    "internvl",
    "llama4",
    "qwen2a",
    "qwen3a",
    "fish_rt_a",
    "glma",
    "higgs_audio",
    "vibevoice_asr",
    "qwen2.5o",
    "voxtral",
    "voxtral_rt",
    "meralion",
    "musicflamingo",
    "lfm2",
    "lfm3vl",
    "d1omni_v",
    "kimivl",
    "paddleocr",
    "lightonocr",
    "cogvlm",
    "janus_pro",
    "dots_ocr",
    "dots3note_v",
    "dots3note_a",
    "deepseekocr",
    "deepseekocr2",
    "deepseek4v",
    "deepseek41v",
    "lfm2a",
    "d1omni_a",
    "lfm3a",
    "glm4v",
    "glm5v",
    "youtuvl",
    "yasa2",
    "kimik25",
    "kimik31",
    "nemotron_v2_vl",
    "nemotron_omni",
    "exaone4_5",
    "hunyuanvl",
    "hy_v4_flash",
    "minicpmv4_6",
    "minicpmv4_7",
    "minicpmo5_5",
    "minicpm_ocr_1_0",
    "granite_speech",
    "nemotron_transcribe",
    "cohere_asr_v2",
    "mimovl",
    "magevl",
    "minimax_m3",
    "granite4_vision",
    "mimo_audio",
    "parakeet",
    "qwen3tts_spkenc",
    "qwen3tts_gen",
    "pockettts_spkenc",
    "pockettts_gen",
    "moshi",
    "moshi_gen",
    "soprano",
    "kokoro",
    "tiny_voca",
    "lfm3a_gen",
    "drama3_gen",
    "zonos3_gen",
    "zonos3_spkenc",
    "yue2_gen",
    "voxcpm2_gen",
    "voxcpm2_spkenc",
    "reverb_gen",
    "reverb_spkenc",
    "minimax_music3_gen",
    "fish_s2_gen",
    "fish_s2_spkenc",
    "muse-glimmer",
    "muse-glimmer-1.5",
    "sensenova_u1",
    "cohere2v",
    "muse-spark-audio",
    "chatterbox",
    "chatterbox_spkenc",
    "inkling2v",
];

/// The projector types this build encodes, by the plan's order
/// (docs/plans/multimodal.md, "Which projector first").
pub const SERVED: &[&str] = &[
    QWEN2VL_MERGER,
    QWEN25VL_MERGER,
    QWEN3VL_MERGER,
    GEMMA3,
    PIXTRAL,
    MLP,
    IDEFICS3,
    INTERNVL,
    RESAMPLER,
    MUSE_GLIMMER,
    MUSE_GLIMMER_1_5,
];

/// MiniCPM-V's (`PROJECTOR_TYPE_MINICPMV`, `models/minicpmv.cpp`): every
/// `clip.minicpmv_version` the pin takes. MiniCPM-V 4.6 and 4.7 and
/// MiniCPM-OCR have strings and a graph of their own.
pub const RESAMPLER: &str = "resampler";

/// Qwen2-VL's merger (`PROJECTOR_TYPE_QWEN2VL`, `models/qwen2vl.cpp`).
pub const QWEN2VL_MERGER: &str = "qwen2vl_merger";

/// Qwen2.5-VL's merger (`PROJECTOR_TYPE_QWEN25VL`), built by the same
/// upstream graph with RMS norms, a SiLU-gated FFN and window attention.
pub const QWEN25VL_MERGER: &str = "qwen2.5vl_merger";

/// Qwen3-VL's merger (`PROJECTOR_TYPE_QWEN3VL`, `models/qwen3vl.cpp`).
pub const QWEN3VL_MERGER: &str = "qwen3vl_merger";

/// Gemma 3's SigLIP tower and pooling projector
/// (`PROJECTOR_TYPE_GEMMA3`, `models/siglip.cpp`).
pub const GEMMA3: &str = "gemma3";

/// Pixtral's 2D-RoPE tower, patch merger and `[IMG_BREAK]` rows
/// (`PROJECTOR_TYPE_PIXTRAL`, `models/pixtral.cpp`): Pixtral 12B and
/// Mistral Small 3.1 and 3.2.
pub const PIXTRAL: &str = "pixtral";

/// LLaVA's two-layer MLP over CLIP (`PROJECTOR_TYPE_MLP`,
/// `models/llava.cpp`): LLaVA 1.5 and, with `mm.3` in the file
/// (`PROJECTOR_TYPE_MLP_NORM`, which has no string of its own), Yi-VL.
pub const MLP: &str = "mlp";

/// Idefics3's SigLIP tower, pixel shuffle and tiles
/// (`PROJECTOR_TYPE_IDEFICS3`, `models/siglip.cpp`): SmolVLM and
/// SmolVLM2.
pub const IDEFICS3: &str = "idefics3";

/// InternVL's ViT, pixel shuffle, MLP and tiles
/// (`PROJECTOR_TYPE_INTERNVL`, `models/internvl.cpp`): InternVL 2.5 and
/// 3.
pub const INTERNVL: &str = "internvl";

/// Muse Glimmer's (`PROJECTOR_TYPE_MUSE_GLIMMER`,
/// `models/muse-glimmer.cpp`).
pub const MUSE_GLIMMER: &str = "muse-glimmer";

/// Muse Glimmer 1.5's (`PROJECTOR_TYPE_MUSE_GLIMMER_1_5`): the same
/// graph, its position table laid the other way round.
pub const MUSE_GLIMMER_1_5: &str = "muse-glimmer-1.5";

/// The projector a served string selects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Projector {
    /// `qwen2vl_merger`: [`crate::mmproj::qwen2vl`].
    Qwen2Vl,
    /// `qwen2.5vl_merger`: the same tower, other parameters
    /// ([`crate::mmproj::config::VisionHparams`]).
    Qwen25Vl,
    /// `qwen3vl_merger`: [`crate::mmproj::qwen3vl`].
    Qwen3Vl,
    /// `gemma3`: [`crate::mmproj::gemma3`].
    Gemma3,
    /// `pixtral`: [`crate::mmproj::pixtral`].
    Pixtral,
    /// `mlp`: [`crate::mmproj::llava`].
    Mlp,
    /// `idefics3`: [`crate::mmproj::idefics3`].
    Idefics3,
    /// `internvl`: [`crate::mmproj::internvl`].
    InternVl,
    /// `resampler` (MiniCPM-V): [`crate::mmproj::minicpmv`].
    Resampler,
    /// `muse-glimmer`: [`crate::mmproj::muse_glimmer`].
    MuseGlimmer,
    /// `muse-glimmer-1.5`: the same tower ([`crate::mmproj::muse_glimmer`]).
    MuseGlimmer15,
}

impl Projector {
    /// The `clip.projector_type` string that selects it, for refusals.
    pub fn name(self) -> &'static str {
        match self {
            Self::Qwen2Vl => QWEN2VL_MERGER,
            Self::Qwen25Vl => QWEN25VL_MERGER,
            Self::Qwen3Vl => QWEN3VL_MERGER,
            Self::Gemma3 => GEMMA3,
            Self::Pixtral => PIXTRAL,
            Self::Mlp => MLP,
            Self::Idefics3 => IDEFICS3,
            Self::InternVl => INTERNVL,
            Self::Resampler => RESAMPLER,
            Self::MuseGlimmer => MUSE_GLIMMER,
            Self::MuseGlimmer15 => MUSE_GLIMMER_1_5,
        }
    }
}

/// What a `clip.projector_type` string means to this build.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProjectorVerdict {
    Served(Projector),
    /// A type libmtmd at the pin encodes and this build does not. The
    /// string, so the refusal names it.
    Refused(String),
    /// A string libmtmd does not know either: it throws "unknown
    /// projector type" on it.
    Unknown(String),
}

/// The one place a projector string is classified.
pub fn classify(projector_type: &str) -> ProjectorVerdict {
    match projector_type {
        QWEN2VL_MERGER => ProjectorVerdict::Served(Projector::Qwen2Vl),
        QWEN25VL_MERGER => ProjectorVerdict::Served(Projector::Qwen25Vl),
        QWEN3VL_MERGER => ProjectorVerdict::Served(Projector::Qwen3Vl),
        GEMMA3 => ProjectorVerdict::Served(Projector::Gemma3),
        PIXTRAL => ProjectorVerdict::Served(Projector::Pixtral),
        MLP => ProjectorVerdict::Served(Projector::Mlp),
        IDEFICS3 => ProjectorVerdict::Served(Projector::Idefics3),
        INTERNVL => ProjectorVerdict::Served(Projector::InternVl),
        RESAMPLER => ProjectorVerdict::Served(Projector::Resampler),
        MUSE_GLIMMER => ProjectorVerdict::Served(Projector::MuseGlimmer),
        MUSE_GLIMMER_1_5 => ProjectorVerdict::Served(Projector::MuseGlimmer15),
        other if UPSTREAM_PROJECTOR_TYPES.contains(&other) => {
            ProjectorVerdict::Refused(other.to_string())
        }
        other => ProjectorVerdict::Unknown(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each served string is one upstream names, and classifies as
    /// served: a served entry with a typo would be a projector nobody
    /// can select.
    #[test]
    fn every_served_type_is_an_upstream_name_and_classifies_as_served() {
        for s in SERVED {
            assert!(
                UPSTREAM_PROJECTOR_TYPES.contains(s),
                "{s} is not upstream's"
            );
            match classify(s) {
                ProjectorVerdict::Served(p) => assert_eq!(p.name(), *s),
                other => panic!("{s}: {other:?}"),
            }
        }
    }

    /// Every other upstream string is refused BY ITS NAME. The
    /// Qwen-family siblings, the projectors upstream serves through
    /// Qwen2.5-VL's window code (`exaone4_5`, `youtuvl`) and Gemma 3's
    /// successors are the ones most likely to be mistaken for a served
    /// type, so they are spelled out.
    #[test]
    fn every_other_upstream_type_is_refused_with_its_own_string() {
        for name in UPSTREAM_PROJECTOR_TYPES {
            if SERVED.contains(name) {
                continue;
            }
            assert_eq!(
                classify(name),
                ProjectorVerdict::Refused(name.to_string()),
                "{name}"
            );
        }
        for sibling in [
            "qwen2.5o",
            "ling3vl",
            "exaone4_5",
            "youtuvl",
            "gemma3nv",
            "gemma4v",
            "gemma4uv",
            "lightonocr",
            "ldp",
            "ldpv2",
            "adapter",
            "minicpmv4_6",
            "minicpmv4_7",
            "minicpm_ocr_1_0",
            "muse-spark-audio",
            // Their text models run (#1254).
            "paddleocr",
            "cogvlm",
            "deepseekocr",
            "deepseekocr2",
        ] {
            assert_eq!(
                classify(sibling),
                ProjectorVerdict::Refused(sibling.to_string())
            );
        }
        assert_eq!(
            classify("qwen9vl_merger"),
            ProjectorVerdict::Unknown("qwen9vl_merger".to_string())
        );
    }

    #[test]
    fn the_upstream_table_has_no_duplicate() {
        let mut seen = std::collections::BTreeSet::new();
        for n in UPSTREAM_PROJECTOR_TYPES {
            assert!(seen.insert(n), "{n} twice");
        }
    }
}
