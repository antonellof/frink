//! The models on this machine that can hold a conversation.

use std::path::{Path, PathBuf};

use frink_models::engine_factory::select_engine_kind;

use super::discover::{discover, Discovered};

/// A model that `frink serve -m` can load and chat with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsableModel {
    pub name: String,
    pub path: PathBuf,
    pub size_bytes: u64,
}

/// Whether this can answer a chat: all of its parts are there, frink has
/// an engine for it, and it is not an encoder, an encoder-decoder, a projector or a
/// draft.
fn usable(found: &Discovered) -> bool {
    let file = found.path.file_name().and_then(|n| n.to_str());
    let runs = match &found.arch {
        Some(arch) => {
            !frink_models::is_embedding_arch(arch)
                && select_engine_kind(arch).is_ok()
                && crate::model::refuse_encoder_decoder(arch).is_none()
        }
        // A checkpoint folder, which has no header to say.
        None => found.path.is_dir(),
    };
    let helper =
        file.is_none_or(|name| found.arch.is_some() && !frink_models::hub::hf_ref::is_model(name));
    runs && !helper && found.incomplete.is_none()
}

/// The models in `dirs` that can hold a conversation, one entry for each
/// file, in the order of the folders.
pub fn usable_models(dirs: &[PathBuf]) -> Vec<UsableModel> {
    let mut seen: Vec<PathBuf> = Vec::new();
    let mut first = |path: &Path| {
        let real = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let new = !seen.contains(&real);
        seen.push(real);
        new
    };
    discover(dirs)
        .into_iter()
        .filter(usable)
        .filter(|m| first(&m.path))
        .map(|m| UsableModel {
            name: m.id,
            path: m.path,
            size_bytes: m.size_bytes,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::test_files::{build_gguf, Kv, TempDir};
    use super::*;

    fn write(dir: &TempDir, name: &str, arch: &'static str) {
        let bytes = build_gguf(
            &[("general.architecture", Kv::Str(arch))],
            &[("token_embd.weight", 4)],
        );
        std::fs::write(dir.0.join(name), bytes).unwrap();
    }

    #[test]
    fn only_a_whole_model_that_chats_is_usable() {
        let dir = TempDir::new("usable");
        write(&dir, "chat-Q4_K_M.gguf", "llama");
        write(&dir, "mmproj-chat.gguf", "clip");
        write(&dir, "dflash-chat.gguf", "llama");
        write(&dir, "embed.gguf", "bert");
        write(&dir, "future.gguf", "no-such-architecture");
        write(&dir, "half-00001-of-00002.gguf", "llama");
        std::fs::write(dir.0.join("broken.gguf"), b"not a model").unwrap();
        std::fs::write(dir.0.join("more.gguf.part"), b"").unwrap();
        // Named twice, listed once.
        let found = usable_models(&[dir.0.clone(), dir.0.join(".")]);
        let names: Vec<&str> = found.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, ["chat-Q4_K_M"]);
        assert!(found[0].size_bytes > 0);
    }
}
