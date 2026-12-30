//! The command line, split into the part for this command and the part
//! for the server it may start.
//!
//! The server's options are not listed here. They are `frink serve`'s,
//! parsed by its own parser, and the ones a new server gets are the
//! user's own words.

use anyhow::{anyhow, Result};
use clap::{Command, Parser};
use frink_core::argv::{arg_for_token, consumes_next};
use frink_server::{Asked, ServerArgs};

/// Options of the server that this command answers for itself: it gives
/// the address and the model in its own way, and a secret by the
/// environment, because arguments can be read with `ps`.
const NOT_FORWARDED: &[&str] = &[
    "model",
    "hf_repo",
    "hf_file",
    "hf_token",
    "host",
    "port",
    "api_key",
    "api_key_file",
];

/// The variables that stand for those options. The server reads them
/// itself, and must not find in them what it is told in another way.
pub(super) const NOT_FORWARDED_ENV: &[&str] = &[
    "LLAMA_ARG_MODEL",
    "LLAMA_ARG_HF_REPO",
    "LLAMA_ARG_HF_FILE",
    "LLAMA_ARG_HOST",
    "LLAMA_ARG_PORT",
    "LLAMA_API_KEY",
    "LLAMA_ARG_API_KEY_FILE",
];

pub(super) struct CommandLine {
    /// The server's options for a new server, as they were typed.
    pub(super) forward: Vec<String>,
    /// What was typed. A running server is held to this much.
    pub(super) typed: Asked,
    /// The same with llama.cpp's variables, as `frink serve` reads them.
    pub(super) asked: Asked,
}

impl CommandLine {
    pub(super) fn of_this_process() -> Result<Self> {
        let argv = crate::argv::rewrite_llama_style_argv(std::env::args().collect())
            .map_err(anyhow::Error::msg)?;
        Self::parse(&argv, |name| std::env::var(name).ok())
    }

    /// `argv` is through [`crate::argv::rewrite_llama_style_argv`].
    fn parse(argv: &[String], env: impl Fn(&str) -> Option<String>) -> Result<Self> {
        let root = crate::argv::built_cli();
        let start = root
            .find_subcommand("start")
            .ok_or_else(|| anyhow!("no `start` command"))?;
        let at = argv
            .iter()
            .position(|word| word == "start")
            .ok_or_else(|| anyhow!("not a `start` command line"))?;
        // `--allow-multiple-instances` may stand before the command.
        let words = argv[1..at].iter().chain(&argv[at + 1..]);
        let server = server_words(start, words, &["keep", "join"]);
        let built = ServerArgs::built_command();
        let with_env = frink_server::llama_env::prepend_llama_arg_env(&built, server.clone(), env)
            .map_err(anyhow::Error::msg)?;
        Ok(CommandLine {
            forward: server_words(&built, server.iter(), NOT_FORWARDED),
            typed: asked(server)?,
            asked: asked(with_env)?,
        })
    }
}

fn asked(words: Vec<String>) -> Result<Asked> {
    let argv = std::iter::once("frink start".to_string()).chain(words);
    ServerArgs::try_parse_from(argv)?.asked()
}

/// The options in `words` up to `--`, each with its value, without the
/// ones in `drop` and without the words that belong to no option.
fn server_words<'a>(
    cmd: &Command,
    words: impl Iterator<Item = &'a String>,
    drop: &[&str],
) -> Vec<String> {
    let mut out = Vec::new();
    let mut words = words.take_while(|word| *word != "--").peekable();
    while let Some(word) = words.next() {
        let Some(arg) = word
            .starts_with('-')
            .then(|| arg_for_token(cmd, word))
            .flatten()
        else {
            continue;
        };
        let mut option = vec![word.clone()];
        if !word.contains('=') {
            if consumes_next(arg) {
                option.extend(words.next().cloned());
            } else if arg.get_action().takes_values() {
                // `--flash-attn [MODE]`.
                option.extend(words.next_if(|next| !next.starts_with('-')).cloned());
            }
        }
        if !drop.contains(&arg.get_id().as_str()) {
            out.extend(option);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(words: &str, env: &[(&str, &str)]) -> CommandLine {
        let argv = std::iter::once("frink").chain(words.split_whitespace());
        let argv =
            crate::argv::rewrite_llama_style_argv(argv.map(str::to_string).collect()).unwrap();
        CommandLine::parse(&argv, |name| {
            let found = env.iter().find(|(n, _)| *n == name);
            found.map(|(_, value)| value.to_string())
        })
        .unwrap()
    }

    #[test]
    fn a_new_server_gets_the_options_as_typed_and_no_secret() {
        let l = line(
            "--allow-multiple-instances start claude -m x.gguf --keep -ngl 0 --port 8401 -c 8192 \
             --api-key s3cret --api-key=other -hft tok --alias a -- -p --port",
            &[],
        );
        assert_eq!(
            l.forward.join(" "),
            "--allow-multiple-instances --n-gpu-layers 0 -c 8192 --alias a"
        );
        assert_eq!(l.asked.model.as_deref(), Some("x.gguf"));
        assert_eq!(l.asked.port, Some(8401));
        assert_eq!(l.asked.keys.as_deref(), Some("s3cret,other"));
        assert_eq!(l.asked.hf_token.as_deref(), Some("tok"));
        assert_eq!(l.asked.alias.as_deref(), Some("a"));
    }

    #[test]
    fn the_agent_may_stand_before_or_after_the_options() {
        for words in ["start -c 64 pi --join", "start pi -c 64 --join"] {
            assert_eq!(line(words, &[]).forward, ["-c", "64"], "{words}");
        }
        // A value may look like an option.
        assert_eq!(
            line("start pi --threads-http -1", &[]).forward,
            ["--threads-http", "-1"]
        );
    }

    /// `frink serve` reads these, so the command that starts it does.
    #[test]
    fn llama_cpp_variables_count_but_were_not_typed() {
        let l = line(
            "start pi",
            &[("LLAMA_ARG_PORT", "8402"), ("LLAMA_ARG_MODEL", "e.gguf")],
        );
        assert_eq!(l.asked.port, Some(8402));
        assert_eq!(l.asked.model.as_deref(), Some("e.gguf"));
        assert_eq!(l.typed.model, None);
        assert!(l.forward.is_empty());
    }
}
