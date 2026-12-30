//! Multimodal projectors (`mmproj-*.gguf`), issue #407: the plan is
//! docs/plans/multimodal.md.
//!
//! What exists (steps 1 to 8): the Qwen2-VL vision tower
//! (`qwen2vl_merger`, and `qwen2.5vl_merger` as its parameters), the
//! Qwen3-VL one (`qwen3vl_merger`), Gemma 3's (`gemma3`, step 7),
//! Pixtral's (`pixtral`, step 7), LLaVA 1.5's and 1.6's (`mlp`, step 7),
//! Idefics3's (`idefics3`, SmolVLM, step 7), InternVL's (`internvl`,
//! step 7), MiniCPM-V's (`resampler`, step 7) and Muse Glimmer's
//! (`muse-glimmer`, `muse-glimmer-1.5`, step 7) loaded ([`config`],
//! [`gemma3`], [`pixtral`], [`llava`], [`idefics3`], [`internvl`],
//! [`minicpmv`], [`muse_glimmer`]), their image
//! preprocessing ([`preprocess`], and [`tiles`] where one image becomes
//! several) and their encoders ([`qwen2vl`], [`qwen3vl`], [`gemma3`],
//! [`pixtral`], [`llava`], [`idefics3`], [`internvl`], [`minicpmv`],
//! [`muse_glimmer`],
//! built from the shared blocks of [`graph`] and [`siglip`]), written once
//! against [`backend::VisionOps`] and run on the host CPU
//! ([`backend::Host`]) or on Metal (`metal`, on a Metal build), where
//! [`placement`] puts them as llama.cpp's `--mmproj-offload` does; held
//! to libmtmd's image embeddings. Every other projector type is refused
//! by name ([`projector`]). [`decode`] tokenizes a prompt around an
//! image, with the text [`markers`] gives each projector, and decodes it
//! through the `qwen2vl`, `qwen3vl`, `qwen3vlmoe`, `gemma3`, `mistral3`, `llama`,
//! `qwen2`, `qwen3` or `muse-glimmer` text tower, held to libmtmd + libllama. [`image`] decodes PNG and JPEG to
//! libmtmd's bytes (step 5); `frink run --mmproj --image` and the
//! server's chat routes reach all of it, and a companion mmproj found
//! beside a model that was not given it is only reported
//! ([`note_mmproj_beside`]).

pub mod backend;
pub mod config;
pub mod cursor;
pub mod decode;
pub mod gemma3;
pub mod graph;
pub mod idefics3;
pub mod image;
pub mod internvl;
pub mod llava;
pub mod markers;
#[cfg(feature = "metal")]
pub mod metal;
pub mod minicpmv;
pub mod muse_glimmer;
pub mod ops;
pub mod pixtral;
pub mod placement;
pub mod preprocess;
pub mod projector;
pub mod qwen2vl;
pub mod qwen3vl;
mod reader;
pub mod siglip;
pub mod target;
pub mod tiles;

use std::path::{Path, PathBuf};

/// Look for `mmproj*.gguf` (case-insensitive) in the same directory as
/// `main_gguf`. Returns the first match by name, if any.
pub fn find_mmproj_beside(main_gguf: &Path) -> Option<PathBuf> {
    let dir = main_gguf.parent()?;
    let mut matches: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false)
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| {
                        let lower = n.to_ascii_lowercase();
                        lower.starts_with("mmproj")
                    })
                    .unwrap_or(false)
        })
        .collect();
    matches.sort();
    matches.into_iter().next()
}

/// The note for a model with a projector beside it, on stderr. As in
/// llama.cpp, `-m` alone does not load one, so it says how to; it is true
/// whether or not this load named one.
pub fn note_mmproj_beside(main_gguf: &Path) {
    if let Some(mmproj) = find_mmproj_beside(main_gguf) {
        eprintln!("{}", beside_note(&mmproj, main_gguf));
    }
}

fn beside_note(mmproj: &Path, main_gguf: &Path) -> String {
    format!(
        "frink: note: {} is beside {}. A projector is used only when it is named: with \
         --mmproj, or as \"mmproj\" in POST /admin/models/load (see {})",
        mmproj.display(),
        main_gguf.display(),
        config::PLAN_DOC
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Write;

    #[test]
    fn finds_mmproj_next_to_main() {
        let dir = std::env::temp_dir().join(format!("frink_mmproj_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let main = dir.join("model-Q4_K_M.gguf");
        let mm = dir.join("mmproj-f16.gguf");
        fs::File::create(&main).unwrap().write_all(b"x").unwrap();
        fs::File::create(&mm).unwrap().write_all(b"y").unwrap();
        let found = find_mmproj_beside(&main).expect("mmproj");
        assert_eq!(found, mm);
        // Images do work: the note says how, and not that they do not.
        let note = beside_note(&found, &main);
        assert!(note.contains("--mmproj") && note.contains("/admin/models/load"));
        assert!(!note.contains("not implemented"), "{note}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn none_when_no_mmproj() {
        let dir = std::env::temp_dir().join(format!("frink_nomm_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let main = dir.join("only.gguf");
        fs::File::create(&main).unwrap().write_all(b"x").unwrap();
        assert!(find_mmproj_beside(&main).is_none());
        let _ = fs::remove_dir_all(&dir);
    }
}
