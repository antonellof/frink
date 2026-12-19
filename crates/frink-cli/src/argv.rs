//! `frink`'s argv before clap sees it: the implicit `run`, and
//! llama.cpp's single-dash names.
//!
//! Both halves are DERIVED from the clap `Command`, not from a list
//! beside it. There used to be two lists here, `SUBCOMMANDS` (which
//! words are subcommands, so `frink serve` is not an implicit `run`)
//! and a table of fourteen short spellings (`-ngl`, `-hf`, `-npp`, ...),
//! and a third table of the same kind in frink-server. The server's
//! rewrote `-np`/`-cb`/`-b` and this one did not, so `frink serve -np 4`
//! failed where `frink-server -np 4` worked. Now an argument's
//! `visible_alias = "np"` is the spelling, on every front end at once
//! ([`frink_core::argv`]).

use clap::{Command, CommandFactory, FromArgMatches};

use crate::Cli;

/// The root command, built, so globals are propagated into every
/// subcommand and help/version exist as arguments.
///
/// This is the command `main` parses with, not a copy of it: the
/// llama.cpp flag census (`llama_flags.rs`) reads the same tree, so a
/// spelling it counts as accepted is one the binary accepts.
pub(crate) fn built_cli() -> Command {
    let mut cmd = Cli::command();
    // `--version` on every subcommand (`propagate_version` on `Cli`)
    // prints `frink <version>`, not clap's `frink-run <version>`, a
    // binary that does not exist. `serve` names itself `frink-server`.
    let names: Vec<String> = cmd
        .get_subcommands()
        .filter(|s| s.get_display_name().is_none())
        .map(|s| s.get_name().to_string())
        .collect();
    for name in names {
        cmd = cmd.mut_subcommand(name, |s| s.display_name("frink"));
    }
    let mut cmd = frink_core::argv::with_usage_alias(cmd);
    cmd.build();
    cmd
}

/// `argv` (already through [`rewrite_llama_style_argv`]) parsed against
/// [`built_cli`].
pub(crate) fn parse(argv: Vec<String>) -> Result<Cli, clap::Error> {
    let matches = built_cli().try_get_matches_from(argv)?;
    Cli::from_arg_matches(&matches)
}

/// Rewrite `frink -m …` into `frink run -m …`, and every llama.cpp
/// single-dash name into the long spelling clap parses.
///
/// Errors on a single-dash token of several letters that names no flag
/// of the subcommand, rather than letting clap read `-md x` as `-m d x`.
pub(crate) fn rewrite_llama_style_argv(args: Vec<String>) -> Result<Vec<String>, String> {
    if args.len() < 2 {
        return Ok(args);
    }
    let root = built_cli();
    // A `global = true` flag that takes no value is allowed to precede
    // the subcommand it applies to, so `frink --allow-multiple-instances
    // serve` has to find `serve` at position 2. One that took a value
    // would make position 2 its value, not a subcommand, so only
    // value-less globals are skipped.
    let skippable = |token: &str| {
        frink_core::argv::arg_for_token(&root, token)
            .is_some_and(|a| a.is_global_set() && !a.get_action().takes_values())
    };
    let first_word = args
        .iter()
        .skip(1)
        .position(|a| !skippable(a))
        .map(|offset| offset + 1)
        .unwrap_or(1);
    let first = args[first_word].as_str();
    if matches!(first, "-h" | "--help" | "--usage" | "-V" | "--version") {
        return Ok(args);
    }
    let (head, sub_name, tail) = match root.find_subcommand(first) {
        Some(sub) => (
            args[..=first_word].to_vec(),
            sub.get_name().to_string(),
            args[first_word + 1..].to_vec(),
        ),
        None => {
            let mut head = vec![args[0].clone(), "run".to_string()];
            head.extend(args[1..first_word].iter().cloned());
            (head, "run".to_string(), args[first_word..].to_vec())
        }
    };
    let sub = root
        .find_subcommand(&sub_name)
        .expect("the subcommand was just found by this name");
    // Without the feature, `serve` is a stub that swallows its
    // arguments to explain itself; they are nobody's flags to rewrite.
    let tail = if cfg!(feature = "serve") || sub_name != "serve" {
        frink_core::argv::expand_single_dash_names(sub, tail)?
    } else {
        tail
    };
    #[cfg(feature = "serve")]
    let tail = if sub_name == "serve" {
        frink_server::llama_env::prepend_llama_arg_env(sub, tail, |k| std::env::var(k).ok())?
    } else {
        tail
    };
    let mut out = head;
    out.extend(tail);
    Ok(out)
}

/// llama.cpp's multimodal flags (`common/arg.cpp`: the `mtmd` group and
/// `llama-mtmd-cli`'s inputs) other than the ones `frink run` accepts
/// (`-mm`/`--mmproj` and `--image`, docs/plans/multimodal.md, step 5),
/// which frink does not accept (ADR 0005: a flag
/// accepted but not honoured is an error): a command line using one is
/// refused by clap as an unknown argument, and [`multimodal_note`] says
/// why and where the plan is. `multimodal_flags_are_the_censuss_mtmd_rows`
/// holds the two lists to `tests/llama_cpp_flags.txt`.
pub(crate) const MULTIMODAL_FLAGS: &[&str] = &[
    "-mmu",
    "--mmproj-url",
    "--mmproj-auto",
    "--no-mmproj",
    "--no-mmproj-auto",
    "-mmdev",
    "--mmproj-device",
    "--audio",
    "--video",
    "--video-fps",
    "--video-timestamp-interval",
    "--video-ffmpeg-dir",
    "--image-min-tokens",
    "--image-max-tokens",
];

/// The note appended to a command-line error when `args` uses one of
/// [`MULTIMODAL_FLAGS`].
pub(crate) fn multimodal_note(args: &[String]) -> Option<String> {
    let flag = args.iter().skip(1).find_map(|a| {
        let name = a.split_once('=').map_or(a.as_str(), |(n, _)| n);
        MULTIMODAL_FLAGS.contains(&name).then_some(name)
    })?;
    Some(format!(
        "note: `{flag}` is llama.cpp's multimodal input, which frink does not accept yet: \
         frink takes `--mmproj`, `--image` and `--mmproj-offload` only (audio is issue \
         #855, the rest of the image plan is issue #407, docs/plans/multimodal.md)"
    ))
}

#[cfg(test)]
mod multimodal_tests {
    use super::*;

    /// The media flags `frink run` accepts; the test below parses each.
    const ACCEPTED_MULTIMODAL_FLAGS: &[&str] = &[
        "-mm",
        "--mmproj",
        "--image",
        "--mmproj-offload",
        "--no-mmproj-offload",
    ];

    /// Every llama.cpp spelling of an `mmproj` / media flag is in the
    /// list, and nothing else is: the list and the census cannot drift.
    #[test]
    fn multimodal_flags_are_the_censuss_mtmd_rows() {
        let table = include_str!("../tests/llama_cpp_flags.txt");
        let mut census: Vec<&str> = table
            .lines()
            .filter(|l| !l.starts_with('#'))
            .filter_map(|l| {
                let cols: Vec<&str> = l.split('\t').collect();
                let spellings = cols.get(1)?;
                let media = ["mmproj", "--image", "--audio", "--video"];
                media.iter().any(|m| spellings.contains(m)).then_some(cols)
            })
            .flat_map(|cols| {
                [cols[1], cols[2]]
                    .into_iter()
                    .filter(|s| *s != "-")
                    .flat_map(|s| s.split(','))
                    .collect::<Vec<_>>()
            })
            .collect();
        census.sort_unstable();
        let mut ours = MULTIMODAL_FLAGS.to_vec();
        ours.extend(ACCEPTED_MULTIMODAL_FLAGS);
        ours.sort_unstable();
        assert_eq!(ours, census);
    }

    /// The refusal of `--audio` names the plans; a command line without a
    /// refused media flag gets no note, and the accepted ones parse,
    /// every spelling, repeated.
    #[test]
    fn an_audio_flag_is_refused_with_the_plan_named_and_image_parses() {
        let argv = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let note = multimodal_note(&argv(&["frink", "-m", "x.gguf", "--audio=a.wav"])).unwrap();
        assert!(note.contains("`--audio`") && note.contains("#855"));
        assert!(multimodal_note(&argv(&["frink", "-mmu", "http://x"])).is_some());
        assert!(multimodal_note(&argv(&["frink", "-m", "x.gguf", "-p", "--video"])).is_some());
        assert!(multimodal_note(&argv(&["frink", "-m", "x.gguf", "--image", "a.png"])).is_none());
        assert!(parse(argv(&["frink", "run", "-m", "x.gguf", "--audio", "a.wav"])).is_err());
        assert!(parse(argv(&["frink", "run", "-m", "x.gguf", "--video", "a.mp4"])).is_err());
        let cli = parse(
            rewrite_llama_style_argv(argv(&[
                "frink",
                "-m",
                "x.gguf",
                "-mm",
                "p.gguf",
                "--image",
                "a.png,b.png",
                "--image=c.png",
            ]))
            .unwrap(),
        )
        .unwrap();
        let crate::Commands::Run(run) = cli.command else {
            panic!("not run")
        };
        assert_eq!(run.mmproj.as_deref(), Some("p.gguf"));
        assert_eq!(run.image, ["a.png,b.png", "c.png"]);
        let cli = parse(argv(&["frink", "run", "-m", "x.gguf", "--mmproj=p.gguf"])).unwrap();
        let crate::Commands::Run(run) = cli.command else {
            panic!("not run")
        };
        assert_eq!(run.mmproj.as_deref(), Some("p.gguf"));
    }
}
