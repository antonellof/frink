//! Which model, when none was named: the only one there is, else the
//! user says. A guess is never made in silence.

use std::io::{BufRead, IsTerminal, Write};
use std::path::PathBuf;

use anyhow::{bail, Result};
use frink_models::hub::hf_ref;
use frink_server::UsableModel;

/// The folders frink keeps models in: `FRINK_MODEL_DIR`, `./models`
/// (`frink download`), and the caches of `-hf` and `frink pull`.
pub(super) fn folders() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    dirs.extend(std::env::var_os("FRINK_MODEL_DIR").map(PathBuf::from));
    dirs.push(PathBuf::from("models"));
    let pulled = std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache/frink/hf"));
    for cache in [Some(hf_ref::cache_dir().join("hub")), pulled]
        .into_iter()
        .flatten()
    {
        let mut repos: Vec<PathBuf> = std::fs::read_dir(cache)
            .into_iter()
            .flatten()
            .filter_map(|entry| Some(entry.ok()?.path()))
            .filter(|path| path.is_dir())
            .collect();
        repos.sort();
        dirs.extend(repos);
    }
    dirs
}

pub(super) fn choose(models: &[UsableModel]) -> Result<UsableModel> {
    let terminal = std::io::stdin().is_terminal() && std::io::stderr().is_terminal();
    let mut stdin = std::io::stdin().lock();
    choose_from(models, terminal.then_some(&mut stdin as &mut dyn BufRead))
}

/// `user` is who can be asked, if anyone.
fn choose_from(models: &[UsableModel], user: Option<&mut dyn BufRead>) -> Result<UsableModel> {
    if let [only] = models {
        return Ok(only.clone());
    }
    if models.is_empty() {
        bail!(
            "no model was named, and there is none in FRINK_MODEL_DIR, ./models or frink's \
             cache. Name a file with -m, or a repository to download with -hf"
        );
    }
    let list: String = models
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let gib = m.size_bytes as f64 / (1u64 << 30) as f64;
            format!(
                "  {}. {} ({gib:.1} GiB)\n     {}\n",
                i + 1,
                m.name,
                m.path.display()
            )
        })
        .collect();
    let Some(user) = user else {
        bail!("no model was named, and there are several. Name one with -m:\n\n{list}");
    };
    eprint!(
        "Models on this machine:\n\n{list}\nWhich one? [1-{}] ",
        models.len()
    );
    std::io::stderr().flush()?;
    let mut answer = String::new();
    user.read_line(&mut answer)?;
    let picked = answer.trim().parse::<usize>().ok();
    match picked.and_then(|n| models.get(n.checked_sub(1)?)) {
        Some(model) => Ok(model.clone()),
        None => bail!("no model chosen. Name one with -m"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn models(names: &[&str]) -> Vec<UsableModel> {
        let model = |name: &&str| UsableModel {
            name: name.to_string(),
            path: format!("/m/{name}.gguf").into(),
            size_bytes: 1 << 30,
        };
        names.iter().map(model).collect()
    }

    #[test]
    fn the_only_model_is_taken_and_none_is_an_error() {
        assert_eq!(choose_from(&models(&["a"]), None).unwrap().name, "a");
        let none = choose_from(&[], None).unwrap_err().to_string();
        assert!(none.contains("-m") && none.contains("-hf"), "{none}");
    }

    #[test]
    fn several_are_listed_and_never_guessed() {
        let two = models(&["a", "b"]);
        let listed = choose_from(&two, None).unwrap_err().to_string();
        assert!(listed.contains("/m/a.gguf") && listed.contains("/m/b.gguf"));
        let answer = |text: &str| choose_from(&two, Some(&mut text.as_bytes()));
        assert_eq!(answer("2\n").unwrap().name, "b");
        for wrong in ["", "\n", "0\n", "3\n", "b\n"] {
            assert!(answer(wrong).is_err(), "{wrong:?}");
        }
    }
}
