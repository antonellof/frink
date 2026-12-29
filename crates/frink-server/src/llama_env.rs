//! llama-server's environment variables (`LLAMA_ARG_*`), as aliases of
//! the flags they stand for.
//!
//! ADR 0005: `llama-server`'s flags AND its environment variables are
//! accepted. llama.cpp reads each variable as the flag it is declared
//! on (`common/arg.cpp`, `set_env`), applies it first, and lets the
//! command line override it. This module does exactly that, from ONE
//! table: each variable becomes its flag, appended to the argv only when
//! the command line did not already give that flag. Every effect a
//! variable has is then the flag's effect, through the one code path the
//! flag already has (`apply_cli_overrides`), so a variable cannot be
//! honoured differently from its flag or validated less strictly.
//!
//! frink's own `FRINK_*` variables stay as they were. A `LLAMA_ARG_*`
//! variable is a flag, so it wins over the `FRINK_*` variable that flag
//! lowers to, exactly as the flag itself would.
//!
//! The table is held to llama.cpp by
//! `crates/frink-cli/src/llama_flags.rs`: every entry must be the
//! variable llama.cpp declares on that flag, and every llama-server
//! flag frink accepts that HAS a variable must have its entry here.

use clap::Command;

/// `(llama.cpp env var, frink-server long flag)`.
pub const LLAMA_ENV_FLAGS: &[(&str, &str)] = &[
    ("LLAMA_ARG_MODEL", "model"),
    ("LLAMA_ARG_HF_REPO", "hf-repo"),
    ("LLAMA_ARG_HF_FILE", "hf-file"),
    ("LLAMA_ARG_OFFLINE", "offline"),
    ("LLAMA_ARG_CTX_SIZE", "ctx-size"),
    ("LLAMA_API_KEY", "api-key"),
    ("LLAMA_ARG_API_KEY_FILE", "api-key-file"),
    ("LLAMA_ARG_ALIAS", "alias"),
    ("LLAMA_ARG_MMPROJ", "mmproj"),
    ("LLAMA_ARG_MMPROJ_OFFLOAD", "mmproj-offload"),
    ("LLAMA_ARG_CHAT_TEMPLATE", "chat-template"),
    ("LLAMA_ARG_CHAT_TEMPLATE_FILE", "chat-template-file"),
    ("LLAMA_ARG_CHAT_TEMPLATE_KWARGS", "chat-template-kwargs"),
    ("LLAMA_ARG_REASONING", "reasoning"),
    ("LLAMA_ARG_REASONING_EFFORT", "reasoning-effort"),
    ("LLAMA_ARG_REASONING_PRESERVE", "reasoning-preserve"),
    ("LLAMA_ARG_CACHE_TYPE_K", "ctk"),
    ("LLAMA_ARG_CACHE_TYPE_V", "ctv"),
    ("LLAMA_ARG_JINJA", "jinja"),
    ("LLAMA_ARG_FLASH_ATTN", "flash-attn"),
    ("LLAMA_ARG_LOAD_MODE", "load-mode"),
    ("LLAMA_ARG_HOST", "host"),
    ("LLAMA_ARG_PORT", "port"),
    ("LLAMA_ARG_THREADS", "threads"),
    ("LLAMA_ARG_DEVICE", "device"),
    ("LLAMA_ARG_N_GPU_LAYERS", "n-gpu-layers"),
    ("LLAMA_ARG_CONT_BATCHING", "cont-batching"),
    ("LLAMA_ARG_N_PARALLEL", "parallel"),
    ("LLAMA_ARG_BATCH", "batch-size"),
    ("LLAMA_ARG_UBATCH", "ubatch-size"),
    ("LLAMA_ARG_SLOT_SAVE_PATH", "slot-save-path"),
    ("LLAMA_ARG_SPEC_DRAFT_MODEL", "model-draft"),
    ("LLAMA_ARG_SPEC_TYPE", "spec-type"),
    ("LLAMA_ARG_DRAFT_MAX", "draft-max"),
    ("LLAMA_ARG_SPEC_DRAFT_P_MIN", "draft-p-min"),
    ("LLAMA_ARG_THINK_BUDGET", "reasoning-budget"),
    ("LLAMA_ARG_PREFILL_ASSISTANT", "prefill-assistant"),
    ("LLAMA_ARG_PROMPT_HINTS", "prompt-hints"),
    // llama.cpp declares the plain `HF_TOKEN` on `--hf-token`, which is
    // also the variable frink's downloader reads, so the two agree.
    ("HF_TOKEN", "hf-token"),
    ("LLAMA_ARG_SSL_KEY_FILE", "ssl-key-file"),
    ("LLAMA_ARG_SSL_CERT_FILE", "ssl-cert-file"),
    ("LLAMA_ARG_CORS_ORIGINS", "cors-origins"),
    ("LLAMA_ARG_THREADS_HTTP", "threads-http"),
    ("LLAMA_ARG_ENDPOINT_METRICS", "metrics"),
    ("LLAMA_ARG_ENDPOINT_SLOTS", "slots"),
    ("LLAMA_ARG_TEMPERATURE", "temp"),
    ("LLAMA_ARG_TOP_K", "top-k"),
    ("LLAMA_ARG_TOP_P", "top-p"),
    ("LLAMA_ARG_MIN_P", "min-p"),
    ("LLAMA_ARG_REPEAT_PENALTY", "repeat-penalty"),
    ("LLAMA_ARG_PRESENCE_PENALTY", "presence-penalty"),
    ("LLAMA_ARG_FREQUENCY_PENALTY", "frequency-penalty"),
];

/// llama.cpp's `is_truthy` / `is_falsey`, through the one copy of them
/// ([`frink_core::argv::llama_switch`]). A switch's variable has no
/// `auto`, so that spelling is refused here like any other.
fn switch_value(value: &str) -> Option<bool> {
    use frink_core::argv::Switch;
    match frink_core::argv::llama_switch(value)? {
        Switch::On => Some(true),
        Switch::Off => Some(false),
        Switch::Auto => None,
    }
}

/// Prepends the flag of every set variable in [`LLAMA_ENV_FLAGS`] to
/// `tail` (the arguments after the program or subcommand name), unless
/// `tail` already gives that flag. Before it, because llama.cpp applies
/// the variable first: between two flags where the last wins, such as
/// `--chat-template` and `--chat-template-file`, the command line has to
/// come last.
///
/// `cmd` is the server's BUILT command. A switch (a flag with no value)
/// takes llama.cpp's truthy/falsy spellings; falsy selects its `--no-`
/// twin when there is one and does nothing otherwise, which is what
/// upstream does for a flag with no negation. The `LLAMA_ARG_NO_*`
/// spelling upstream also reads for a negatable flag means falsy.
pub fn prepend_llama_arg_env(
    cmd: &Command,
    tail: Vec<String>,
    env: impl Fn(&str) -> Option<String>,
) -> Result<Vec<String>, String> {
    let mut from_env = Vec::new();
    let given: Vec<String> = tail
        .iter()
        .filter_map(|t| frink_core::argv::arg_for_token(cmd, t))
        .map(|a| a.get_id().to_string())
        .collect();
    for &(var, long) in LLAMA_ENV_FLAGS {
        let flag = format!("--{long}");
        let arg = frink_core::argv::arg_for_token(cmd, &flag)
            .ok_or_else(|| format!("{var} names --{long}, which this command does not have"))?;
        if given.iter().any(|id| id == arg.get_id().as_str()) {
            continue;
        }
        if arg.get_action().takes_values() {
            if let Some(value) = env(var) {
                from_env.push(format!("{flag}={value}"));
            }
            continue;
        }
        let negated = var.replacen("LLAMA_ARG_", "LLAMA_ARG_NO_", 1);
        let (value, source) = match env(var) {
            Some(v) => (v, var.to_string()),
            None if negated != var && env(&negated).is_some() => ("0".to_string(), negated),
            None => continue,
        };
        match switch_value(value.trim()) {
            Some(true) => from_env.push(flag),
            Some(false) => {
                let off = format!("--no-{long}");
                if frink_core::argv::arg_for_token(cmd, &off).is_some() {
                    from_env.push(off);
                }
            }
            None => {
                return Err(format!(
                    "{source}={value}: expected one of on/off, true/false, 1/0, enabled/disabled"
                ))
            }
        }
    }
    from_env.extend(tail);
    Ok(from_env)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::{CommandFactory, Parser};
    use serde_json::json;

    fn built() -> Command {
        let mut cmd = crate::ServerArgs::command();
        cmd.build();
        cmd
    }

    fn with_env(tail: &[&str], vars: &[(&str, &str)]) -> Result<Vec<String>, String> {
        prepend_llama_arg_env(
            &built(),
            tail.iter().map(|s| s.to_string()).collect(),
            |k| {
                vars.iter()
                    .find(|(name, _)| *name == k)
                    .map(|(_, v)| v.to_string())
            },
        )
    }

    /// Every entry names a flag the server has. The function refuses at
    /// startup otherwise, and that refusal must never reach a user.
    #[test]
    fn every_entry_names_a_flag_the_server_has() {
        let cmd = built();
        for (var, long) in LLAMA_ENV_FLAGS {
            assert!(
                frink_core::argv::arg_for_token(&cmd, &format!("--{long}")).is_some(),
                "{var} -> --{long}"
            );
        }
    }

    /// llama.cpp applies the environment first and the command line
    /// over it, so a flag on the command line wins.
    #[test]
    fn a_variable_is_its_flag_unless_the_command_line_gave_that_flag() {
        assert_eq!(
            with_env(&[], &[("LLAMA_ARG_CTX_SIZE", "8192")]).unwrap(),
            ["--ctx-size=8192"]
        );
        assert_eq!(
            with_env(&["-c", "4096"], &[("LLAMA_ARG_CTX_SIZE", "8192")]).unwrap(),
            ["-c", "4096"]
        );
        assert_eq!(
            with_env(&["--np", "2"], &[("LLAMA_ARG_N_PARALLEL", "8")]).unwrap(),
            ["--np", "2"]
        );
    }

    /// A negative value must reach the flag as a value, not as a flag.
    /// llama.cpp applies a variable first and the command line over it.
    /// Between two flags where the last wins, the variable used to land
    /// after the command line and beat an explicit flag.
    #[test]
    fn a_variable_comes_before_the_command_line_so_the_command_line_wins() {
        assert_eq!(
            with_env(
                &["--chat-template-file", "t.jinja"],
                &[("LLAMA_ARG_CHAT_TEMPLATE", "{{ x }}")]
            )
            .unwrap(),
            ["--chat-template={{ x }}", "--chat-template-file", "t.jinja"]
        );
    }

    /// A pair of switches: the variable's value picks the spelling, and
    /// the command line's own spelling still comes after it.
    #[test]
    fn llama_arg_reasoning_preserve_is_the_preserve_pair() {
        let preserve = |tail: &[&str], value: &str| {
            let argv = with_env(tail, &[("LLAMA_ARG_REASONING_PRESERVE", value)]).unwrap();
            let args = crate::ServerArgs::try_parse_from(
                std::iter::once("frink-server".to_string()).chain(argv.clone()),
            )
            .unwrap();
            let flags = crate::cli::template_flags(&args).unwrap();
            (argv, flags.kwargs["preserve_reasoning"].clone())
        };
        let (argv, keep) = preserve(&[], "0");
        assert_eq!(
            (argv.as_slice(), keep),
            (&["--no-reasoning-preserve".to_string()][..], json!(false))
        );
        let (argv, keep) = preserve(&[], "on");
        assert_eq!(
            (argv.as_slice(), keep),
            (&["--reasoning-preserve".to_string()][..], json!(true))
        );
        let (_, keep) = preserve(&["--no-reasoning-preserve"], "1");
        assert_eq!(keep, json!(false));
    }

    #[test]
    fn a_negative_value_stays_a_value() {
        let tail = with_env(&[], &[("LLAMA_ARG_THINK_BUDGET", "-1")]).unwrap();
        let args =
            crate::ServerArgs::try_parse_from(std::iter::once("frink-server".into()).chain(tail));
        assert!(args.is_ok(), "{args:?}");
    }

    #[test]
    fn switches_take_llama_cpps_truthy_and_falsy_spellings() {
        assert_eq!(
            with_env(&[], &[("LLAMA_ARG_CONT_BATCHING", "on")]).unwrap(),
            ["--cont-batching"]
        );
        assert_eq!(
            with_env(&[], &[("LLAMA_ARG_CONT_BATCHING", "false")]).unwrap(),
            ["--no-cont-batching"]
        );
        assert_eq!(
            with_env(&[], &[("LLAMA_ARG_NO_CONT_BATCHING", "1")]).unwrap(),
            ["--no-cont-batching"]
        );
        let err = with_env(&[], &[("LLAMA_ARG_JINJA", "maybe")]).unwrap_err();
        assert!(err.contains("LLAMA_ARG_JINJA=maybe"), "{err}");
    }

    /// `LLAMA_ARG_OFFLINE` is llama.cpp's `--offline`: truthy turns it
    /// on, and falsy does nothing, since upstream has no `--no-offline`.
    #[test]
    fn llama_arg_offline_is_the_offline_switch() {
        assert_eq!(
            with_env(&[], &[("LLAMA_ARG_OFFLINE", "1")]).unwrap(),
            ["--offline"]
        );
        assert!(with_env(&[], &[("LLAMA_ARG_OFFLINE", "0")])
            .unwrap()
            .is_empty());
        let tail = with_env(
            &["--hf-repo", "org/repo:Q4_K_M"],
            &[("LLAMA_ARG_OFFLINE", "true")],
        )
        .unwrap();
        let args =
            crate::ServerArgs::try_parse_from(std::iter::once("frink-server".into()).chain(tail));
        assert!(args.is_ok(), "{args:?}");
    }
}
