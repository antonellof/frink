use std::path::Path;

use serde_json::Value;

use super::*;

const SECRET: &str = "s3cret-key";
const DIR: &str = "/run/session";

fn target(key: Option<&str>) -> Target {
    Target {
        base: "http://127.0.0.1:8401".into(),
        model: "local".into(),
        context: Some(32_768),
        images: false,
        key: key.map(str::to_string),
    }
}

fn launch_as(id: &str, target: &Target, major: Option<u32>) -> Launch {
    let user = ["-x".to_string(), "do it".to_string()];
    agent(id)
        .unwrap()
        .launch(target, Path::new(DIR), major, &user)
        .unwrap()
}

fn launch(id: &str, target: &Target) -> Launch {
    launch_as(id, target, None)
}

fn env<'a>(launch: &'a Launch, name: &str) -> Option<&'a str> {
    let found = launch.env.iter().find(|(set, _)| *set == name);
    found.map(|(_, value)| value.as_str())
}

/// Everything an agent is told, in one text.
fn all_of(launch: &Launch) -> String {
    let env = launch
        .env
        .iter()
        .map(|(name, value)| format!("{name}={value}"));
    let files = launch.files.iter().map(|f| f.contents.clone());
    let words = launch.args.iter().cloned().chain(env).chain(files);
    words.collect::<Vec<_>>().join("\n")
}

#[test]
fn every_agent_is_told_the_server_the_model_and_the_context() {
    for a in AGENTS {
        let launch = launch(a.id, &target(None));
        assert_eq!(launch.program, a.program);
        let told = all_of(&launch);
        for part in ["http://127.0.0.1:8401", "local", "32768"] {
            assert!(told.contains(part), "{}: {part} in {told}", a.id);
        }
        assert!(a.install.starts_with("curl -fsSL https://"), "{}", a.id);
        // The user's words come last and as they are.
        assert!(launch.args.ends_with(&["-x".into(), "do it".into()]));
    }
}

/// Arguments can be read by everybody with `ps`.
#[test]
fn a_key_is_given_and_never_in_an_argument() {
    for a in AGENTS {
        let told = launch(a.id, &target(Some(SECRET)));
        assert!(told.env.iter().any(|(_, v)| v == SECRET), "{}", a.id);
        assert!(!told.args.join(" ").contains(SECRET), "{}", a.id);
        for file in told.files {
            // Claude Code's settings win over the environment, so there
            // the key is in both.
            let holds = file.contents.contains(SECRET);
            assert_eq!(holds, a.id == "claude", "{}", file.name);
        }
    }
    assert!(!format!("{:?}", target(Some(SECRET))).contains(SECRET));
}

#[test]
fn no_key_of_a_model_provider_is_passed_on() {
    for a in AGENTS {
        for key in [None, Some(SECRET)] {
            let told = launch(a.id, &target(key));
            for name in PROVIDER_ENV.iter().chain([&KEY_ENV]) {
                let set = env(&told, name).is_some();
                assert_ne!(told.env_remove.contains(name), set, "{}: {name}", a.id);
            }
            assert!(env(&told, "OPENAI_API_KEY").is_none());
            assert!(env(&told, "ANTHROPIC_API_KEY").is_none());
        }
    }
    // The project's own tools may need these.
    for kept in ["GITHUB_TOKEN", "HF_TOKEN", "AWS_ACCESS_KEY_ID"] {
        assert!(!PROVIDER_ENV.contains(&kept));
    }
}

/// No argument or variable names a file of the user's own.
#[test]
fn only_files_of_the_session_are_named() {
    for a in AGENTS {
        let told = launch(a.id, &target(None));
        for own in ["/.claude", "/.codex", "/.pi", "/.config"] {
            assert!(!all_of(&told).contains(own), "{}: {own}", a.id);
        }
        for file in &told.files {
            let path = format!("{DIR}/{}", file.name);
            assert!(told.args.contains(&path), "{}: {path}", a.id);
        }
    }
}

#[test]
fn claude_code_has_one_model_under_every_name_and_no_other_traffic() {
    let told = launch("claude", &target(None));
    for name in [
        "ANTHROPIC_MODEL",
        "ANTHROPIC_DEFAULT_OPUS_MODEL",
        "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        "ANTHROPIC_DEFAULT_FABLE_MODEL",
        "CLAUDE_CODE_SUBAGENT_MODEL",
    ] {
        assert_eq!(env(&told, name), Some("local"), "{name}");
    }
    assert_eq!(env(&told, "ANTHROPIC_AUTH_TOKEN"), Some("none"));
    assert_eq!(env(&told, "CLAUDE_CODE_MAX_CONTEXT_TOKENS"), Some("32768"));
    assert_eq!(env(&told, "CLAUDE_CODE_MAX_OUTPUT_TOKENS"), Some("8192"));
    for off in [
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
        "DISABLE_TELEMETRY",
        "DISABLE_AUTOUPDATER",
        "CLAUDE_CODE_DISABLE_TERMINAL_TITLE",
    ] {
        assert_eq!(env(&told, off), Some("1"), "{off}");
    }
}

/// The user's settings file may set any of these, and it wins over the
/// environment. `--settings` wins over it.
#[test]
fn claude_codes_settings_repeat_the_environment_and_clear_the_rest() {
    let told = launch("claude", &target(Some(SECRET)));
    let settings: Value = serde_json::from_str(&told.files[0].contents).unwrap();
    for (name, value) in &told.env {
        assert_eq!(settings["env"][name], value.as_str(), "{name}");
    }
    for name in ["ANTHROPIC_API_KEY", "CLAUDE_CODE_USE_BEDROCK"] {
        assert_eq!(settings["env"][name], "", "{name}");
        assert!(told.env_remove.contains(&name), "{name}");
    }
    let claude = agent("claude").unwrap();
    let own = |arg: &str| claude.check(&[arg.to_string()]);
    assert!(own("--settings").is_err() && own("--settings=x").is_err());
    assert!(own("--setting-sources").is_ok());
}

/// Claude Code goes by its own idea of a model it knows by name, also
/// where the server says otherwise.
#[test]
fn claude_code_is_not_told_a_name_it_knows() {
    for (served, asked) in [
        ("Qwen3-8B", "Qwen3-8B"),
        ("Claude-Distill-8B", "local"),
        ("x[1m]", "local"),
    ] {
        let mut target = target(None);
        target.model = served.into();
        let told = launch("claude", &target);
        assert_eq!(env(&told, "ANTHROPIC_MODEL"), Some(asked), "{served}");
    }
}

fn codex_settings(told: &Launch) -> Vec<&str> {
    let pairs = told.args.chunks(2).filter(|pair| pair[0] == "-c");
    pairs.map(|pair| pair[1].as_str()).collect()
}

#[test]
fn codex_has_a_provider_of_its_own_and_no_openai_login() {
    let told = launch("codex", &target(None));
    let settings = codex_settings(&told);
    for want in [
        r#"model="local""#,
        r#"model_provider="frink""#,
        r#"model_providers.frink.base_url="http://127.0.0.1:8401/v1""#,
        r#"model_providers.frink.wire_api="responses""#,
        "model_providers.frink.requires_openai_auth=false",
        "model_context_window=32768",
        "check_for_update_on_startup=false",
        "analytics.enabled=false",
    ] {
        assert!(settings.contains(&want), "{want} in {settings:?}");
    }
    assert!(!told.args.join(" ").contains("env_key"));
    let keyed = launch("codex", &target(Some(SECRET)));
    let named = r#"model_providers.frink.env_key="FRINK_API_KEY""#;
    assert!(codex_settings(&keyed).contains(&named));
    // A name cannot leave its string.
    let mut odd = target(None);
    odd.model = r#"a" b"#.into();
    assert!(codex_settings(&launch("codex", &odd)).contains(&r#"model="a\" b""#));
}

fn pi_provider(told: &Launch) -> Value {
    let file = &told.files[0].contents;
    let (start, end) = (file.find("\"frink\", ").unwrap(), file.rfind(");").unwrap());
    serde_json::from_str(&file[start + "\"frink\", ".len()..end]).unwrap()
}

#[test]
fn pi_loads_a_provider_from_a_file_of_the_session() {
    let told = launch("pi", &target(None));
    assert_eq!(
        told.args[..6],
        [
            "-e",
            "/run/session/frink-provider.ts",
            "--provider",
            "frink",
            "--model",
            "local"
        ]
    );
    assert_eq!(env(&told, "PI_OFFLINE"), Some("1"));
    let provider = pi_provider(&told);
    assert_eq!(provider["baseUrl"], "http://127.0.0.1:8401/v1");
    assert_eq!(provider["api"], "openai-completions");
    assert_eq!(provider["apiKey"], "none");
    assert_eq!(provider["models"][0]["contextWindow"], 32768);
    assert_eq!(provider["models"][0]["input"], serde_json::json!(["text"]));
    let mut seeing = target(Some(SECRET));
    seeing.images = true;
    let provider = pi_provider(&launch("pi", &seeing));
    assert_eq!(provider["apiKey"], "$FRINK_API_KEY");
    assert_eq!(provider["models"][0]["input"][1], "image");
}

#[test]
fn opencode_is_configured_as_its_version_reads_it() {
    let config = |major, key| -> (Launch, Value) {
        let told = launch_as("opencode", &target(key), major);
        let text = env(&told, "OPENCODE_CONFIG_CONTENT").unwrap().to_string();
        (told, serde_json::from_str(&text).unwrap())
    };
    let (told, one) = config(Some(1), None);
    assert!(!told.args.contains(&"--standalone".to_string()));
    let provider = &one["provider"]["frink"];
    assert_eq!(provider["options"]["baseURL"], "http://127.0.0.1:8401/v1");
    assert_eq!(provider["models"]["local"]["limit"]["context"], 32768);
    assert_eq!(one["small_model"], "frink/local");

    for major in [Some(2), None] {
        let (told, two) = config(major, None);
        assert_eq!(told.args[0], "--standalone");
        let provider = &two["providers"]["frink"];
        assert_eq!(provider["settings"]["baseURL"], "http://127.0.0.1:8401/v1");
        assert_eq!(provider["models"]["local"]["capabilities"]["tools"], true);
        assert_eq!(two["agents"]["title"]["model"], "frink/local");
    }
    for major in [Some(1), Some(2)] {
        let (_, config) = config(major, Some(SECRET));
        assert_eq!(config["model"], "frink/local");
        assert_eq!(config["share"], "disabled");
        let text = config.to_string();
        assert!(text.contains("{env:FRINK_API_KEY}") && !text.contains(SECRET));
    }
}

#[test]
fn a_context_nobody_knows_is_not_made_up() {
    let mut unknown = target(None);
    unknown.context = None;
    for id in ["claude", "codex", "opencode"] {
        let told = all_of(&launch(id, &unknown)).to_lowercase();
        for word in ["context_tokens", "context_window", "\"limit\""] {
            assert!(!told.contains(word), "{id}: {word}");
        }
    }
}

#[test]
fn a_proxy_is_not_asked_for_this_machine() {
    assert_eq!(without_proxy(None), "127.0.0.1,localhost");
    assert_eq!(
        without_proxy(Some("corp.example, localhost")),
        "corp.example,localhost,127.0.0.1"
    );
}
