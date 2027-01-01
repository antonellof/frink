use super::*;

/// The production rewrite with an EMPTY environment, so a
/// `LLAMA_ARG_*` variable on the test host cannot change a test.
fn rewrite(argv: Vec<String>) -> Vec<String> {
    let mut cmd = ServerArgs::command();
    cmd.build();
    llama_style_argv(&cmd, argv, |_| None).unwrap()
}

/// The server and `frink run` set the same `FRINK_CTK` variable, so
/// they have to agree about which values exist. The server used to
/// accept anything and pass it through, which meant
/// `frink-server --ctk nonsense` served f16 without a word while
/// `frink run --ctk nonsense` refused.
#[test]
fn the_server_accepts_exactly_the_cache_types_the_cli_does() {
    for good in ["f16", "q8_0", "q4_0", "fp8", "q5_1"] {
        let a = ServerArgs::try_parse_from(["frink-server", "--ctk", good]);
        assert!(a.is_ok(), "{good} was refused");
    }
    for bad in ["nonsense", "turbo4", "q3_k"] {
        let e = ServerArgs::try_parse_from(["frink-server", "--ctk", bad])
            .expect_err(&format!("{bad} was accepted"));
        let msg = e.to_string();
        assert!(msg.contains("unsupported cache type"), "{msg}");
    }
}

/// `--ctk` sets K and `--ctv` sets V, as llama-server's do (#788):
/// `-ctv` is one flag, takes the same vocabulary, and
/// `LLAMA_ARG_CACHE_TYPE_V` stands in for it as
/// `LLAMA_ARG_CACHE_TYPE_K` does for `--ctk`.
#[test]
fn ctv_is_llama_servers_v_cache_type_with_its_variable() {
    let a = ServerArgs::try_parse_from(rewrite(
        ["frink-server", "-ctk", "q8_0", "-ctv", "F16"]
            .map(String::from)
            .to_vec(),
    ))
    .unwrap();
    assert_eq!(
        (a.ctk.as_deref(), a.ctv.as_deref()),
        (Some("q8_0"), Some("f16"))
    );
    let e = ServerArgs::try_parse_from(["frink-server", "--cache-type-v", "turbo4"])
        .expect_err("turbo4 was accepted for V");
    assert!(e.to_string().contains("unsupported cache type"), "{e}");

    let mut cmd = ServerArgs::command();
    cmd.build();
    let argv = crate::llama_env::prepend_llama_arg_env(&cmd, Vec::new(), |k| {
        (k == "LLAMA_ARG_CACHE_TYPE_V").then(|| "q8_0".to_string())
    })
    .unwrap();
    assert_eq!(argv, ["--ctv=q8_0"]);
}

#[test]
fn parses_llama_server_style_options() {
    let argv = [
        "frink-server",
        "-m",
        "model.gguf",
        "--host",
        "::1",
        "--port",
        "9000",
        "-t",
        "4",
        "-dev",
        "Metal",
        "-ngl",
        "all",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let args = ServerArgs::try_parse_from(rewrite(argv)).unwrap();

    assert_eq!(args.model.as_deref(), Some("model.gguf"));
    assert_eq!(args.host, Some(IpAddr::V6(std::net::Ipv6Addr::LOCALHOST)));
    assert_eq!(args.port, Some(9000));
    assert_eq!(args.threads, Some(4));
    assert_eq!(args.device, Some(OffloadDevice::Metal));
    assert_eq!(args.n_gpu_layers, Some(GpuLayers::All));
    assert_eq!(
        cli_bind_addr(&args, Some("127.0.0.1:8383")).as_deref(),
        Some("[::1]:9000")
    );
}

#[test]
fn port_zero_survives_argument_parsing_as_a_real_request() {
    // `--port 0` must reach the bind call intact: it is a request
    // for a kernel-assigned port, not a missing value to default to
    // 8383. The address it produces is deliberately provisional --
    // the ready line reports what was actually bound.
    let argv = ["frink-server", "--port", "0"]
        .into_iter()
        .map(String::from)
        .collect();
    let args = ServerArgs::try_parse_from(rewrite(argv)).unwrap();
    assert_eq!(args.port, Some(0));
    assert_eq!(
        cli_bind_addr(&args, Some("127.0.0.1:8383")).as_deref(),
        Some("127.0.0.1:0")
    );
}

#[test]
fn parallel_flag_parses_and_rewrites_np() {
    let argv = ["frink-server", "-np", "4"]
        .into_iter()
        .map(String::from)
        .collect();
    let args = ServerArgs::try_parse_from(rewrite(argv)).unwrap();
    assert_eq!(args.parallel, Some(4));
}

/// `-b` and `-ub` are two tokens in llama.cpp's hand-written
/// parser and one token to clap, which sees `-b` as a short option
/// it has never heard of. The rewrite is what makes a copied
/// `llama-server ... -b 2048 -ub 512` command run here at all.
#[test]
fn batch_flags_parse_and_rewrite_their_llama_cpp_short_forms() {
    let argv = ["frink-server", "-b", "2048", "-ub", "512"]
        .into_iter()
        .map(String::from)
        .collect();
    let args = ServerArgs::try_parse_from(rewrite(argv)).unwrap();
    assert_eq!(args.batch_size, Some(2048));
    assert_eq!(args.ubatch_size, Some(512));
}

/// Zero is not a batch size, and accepting it would make
/// `env_positive` panic the server later with a message naming an
/// environment variable the operator never set.
#[test]
fn a_zero_batch_size_is_refused_by_name_rather_than_lowered_to_the_environment() {
    for flag in ["--batch-size", "--ubatch-size"] {
        let args =
            ServerArgs::try_parse_from(["frink-server", flag, "0"].into_iter().map(String::from))
                .unwrap();
        let err = apply_cli_overrides(&args).unwrap_err().to_string();
        assert!(err.contains(flag), "{flag}: {err}");
    }
}

/// A path that is not a directory is refused at startup rather
/// than on the first save. The repo's rule about gates applies to
/// flags too: a `--slot-save-path` pointing at nothing looks
/// configured until somebody tries to use it, hours later.
#[test]
fn a_slot_save_path_that_is_not_a_directory_is_refused_at_startup() {
    let args = ServerArgs::try_parse_from(
        ["frink-server", "--slot-save-path", "/definitely/not/here"]
            .into_iter()
            .map(String::from),
    )
    .unwrap();
    let err = apply_cli_overrides(&args).unwrap_err().to_string();
    assert!(err.contains("--slot-save-path"), "{err}");
    assert!(
        std::env::var("FRINK_SLOT_SAVE_PATH").is_err(),
        "a refused path must not have been lowered to the environment first"
    );
}

/// llama.cpp's spelling and range (`common/arg.cpp:3608-3614`):
/// `-1`, `0` and `N` parse -- `-1` needs `allow_hyphen_values`, or
/// clap reads it as a flag -- and anything below `-1` is refused by
/// name before it is lowered to the environment.
#[test]
fn reasoning_budget_parses_llama_cpps_range_and_refuses_the_rest() {
    for (value, expect) in [("-1", -1), ("0", 0), ("2000", 2000)] {
        let args = ServerArgs::try_parse_from(
            ["frink-server", "--reasoning-budget", value]
                .into_iter()
                .map(String::from),
        )
        .unwrap();
        assert_eq!(args.reasoning_budget, Some(expect), "{value}");
    }
    let args = ServerArgs::try_parse_from(
        ["frink-server", "--reasoning-budget", "-2"]
            .into_iter()
            .map(String::from),
    )
    .unwrap();
    let err = apply_cli_overrides(&args).unwrap_err().to_string();
    assert!(err.contains("--reasoning-budget"), "{err}");
}

#[test]
fn chat_template_flags_parse_like_llama_server() {
    let args = server_args(&[
        "--chat-template",
        "chatml",
        "--chat-template-kwargs",
        r#"{"a": 1}"#,
        "--chat-template-kwargs",
        r#"{"b": 2}"#,
        "--reasoning-effort",
        "high",
    ]);
    assert_eq!(args.chat_template.as_deref(), Some("chatml"));
    assert_eq!(args.chat_template_kwargs.len(), 2);
    assert_eq!(args.reasoning_effort.as_deref(), Some("high"));
}

/// Both set one thing upstream, so the later one wins there.
#[test]
fn the_later_of_chat_template_and_its_file_wins() {
    let args = server_args(&["--chat-template", "a", "--chat-template-file", "b"]);
    assert_eq!(args.chat_template, None);
    assert!(args.chat_template_file.is_some());
    let args = server_args(&["--chat-template-file", "b", "--chat-template", "a"]);
    assert_eq!(args.chat_template.as_deref(), Some("a"));
    assert_eq!(args.chat_template_file, None);
}

#[test]
fn reasoning_takes_its_short_spelling_and_auto_as_minus_one() {
    let argv = rewrite(vec!["frink-server".into(), "-rea".into(), "-1".into()]);
    let args = ServerArgs::try_parse_from(argv).unwrap();
    assert_eq!(args.reasoning.as_deref(), Some("-1"));
}

#[test]
fn a_bad_chat_template_or_reasoning_value_is_refused_at_startup() {
    for argv in [
        vec!["--reasoning", "maybe"],
        vec!["--chat-template", "llama3"],
        vec!["--chat-template-kwargs", "[1]"],
    ] {
        let args = server_args(&argv);
        assert!(apply_cli_overrides(&args).is_err(), "{argv:?} was accepted");
    }
}

/// llama.cpp's default, both spellings, and the later of the pair
/// winning, as it does upstream.
#[test]
fn reasoning_preserve_is_on_by_default_and_the_later_spelling_wins() {
    let preserve = |argv: &[&str]| {
        template_flags(&server_args(argv)).unwrap().kwargs["preserve_reasoning"].clone()
    };
    assert_eq!(preserve(&[]), serde_json::json!(true));
    assert_eq!(
        preserve(&["--no-reasoning-preserve"]),
        serde_json::json!(false)
    );
    assert_eq!(preserve(&["--reasoning-preserve"]), serde_json::json!(true));
    assert_eq!(
        preserve(&["--reasoning-preserve", "--no-reasoning-preserve"]),
        serde_json::json!(false)
    );
    assert_eq!(
        preserve(&["--no-reasoning-preserve", "--reasoning-preserve"]),
        serde_json::json!(true)
    );
    let error = template_flags(&server_args(&[
        "--no-reasoning-preserve",
        "--chat-template-kwargs",
        r#"{"preserve_reasoning": true}"#,
    ]))
    .unwrap_err();
    assert!(
        error.to_string().contains("--no-reasoning-preserve"),
        "{error}"
    );
}

/// The defaults alone must not replace a FRINK_CHAT_TEMPLATE_KWARGS
/// from the environment; a flag that writes a kwarg does.
#[test]
fn only_a_kwarg_flag_writes_the_kwargs_variable() {
    for argv in [
        &[][..],
        &["--chat-template", "chatml"][..],
        &["--reasoning", "auto"][..],
    ] {
        let flags = template_flags(&server_args(argv)).unwrap();
        assert_eq!(kwargs_env_value(&flags), None, "{argv:?}");
    }
    let flags = template_flags(&server_args(&["--no-reasoning-preserve"])).unwrap();
    assert_eq!(
        kwargs_env_value(&flags).as_deref(),
        Some(r#"{"preserve_reasoning":false}"#)
    );
}

/// Both spellings of llama.cpp's prefill switch parse, and they
/// conflict rather than letting the last one win silently.
#[test]
fn prefill_assistant_has_both_of_llama_cpps_spellings() {
    let on = ServerArgs::try_parse_from(
        ["frink-server", "--prefill-assistant"]
            .into_iter()
            .map(String::from),
    )
    .unwrap();
    assert!(on.prefill_assistant && !on.no_prefill_assistant);
    let off = ServerArgs::try_parse_from(
        ["frink-server", "--no-prefill-assistant"]
            .into_iter()
            .map(String::from),
    )
    .unwrap();
    assert!(off.no_prefill_assistant && !off.prefill_assistant);
    assert!(ServerArgs::try_parse_from(
        [
            "frink-server",
            "--prefill-assistant",
            "--no-prefill-assistant"
        ]
        .into_iter()
        .map(String::from),
    )
    .is_err());
}

/// `-ngl 10` used to offload every layer here, the divergence
/// `frink run` had already been fixed for. A count that cannot be
/// checked against a layer count is refused as well, rather than
/// trusted.
#[test]
fn a_partial_or_uncheckable_gpu_layer_count_is_refused() {
    let args = ServerArgs::try_parse_from(
        // No `-m`: setting `FRINK_MODEL_PATH` here would leak into
        // every other test in this process.
        ["frink-server", "--n-gpu-layers", "10"]
            .into_iter()
            .map(String::from),
    )
    .unwrap();
    let err = apply_cli_overrides(&args).unwrap_err().to_string();
    assert!(err.contains("--n-gpu-layers 10"), "{err}");
}

/// llama.cpp's `--alias` is a comma-separated list; frink serves one
/// name and must not serve `a,b` as a name.
#[test]
fn a_list_of_aliases_is_refused() {
    let args = ServerArgs::try_parse_from(rewrite(
        ["frink-server", "-a", "one,two"]
            .into_iter()
            .map(String::from)
            .collect(),
    ))
    .unwrap();
    let err = apply_cli_overrides(&args).unwrap_err().to_string();
    assert!(err.contains("--alias one,two"), "{err}");
}

#[test]
fn stdin_close_exit_is_opt_in() {
    // Default off: a server whose stdin is /dev/null (systemd, cron,
    // nohup) would otherwise exit the instant it started.
    let args = ServerArgs::try_parse_from(["frink-server"].into_iter().map(String::from)).unwrap();
    assert!(!args.exit_on_stdin_close);
    let args = ServerArgs::try_parse_from(
        ["frink-server", "--exit-on-stdin-close"]
            .into_iter()
            .map(String::from),
    )
    .unwrap();
    assert!(args.exit_on_stdin_close);
}

fn server_args(argv: &[&str]) -> ServerArgs {
    let mut full = vec!["frink-server"];
    full.extend_from_slice(argv);
    ServerArgs::try_parse_from(full).unwrap_or_else(|e| panic!("{argv:?}: {e}"))
}

/// HTTPS needs the key and the certificate; one of them alone is
/// refused instead of serving plain HTTP with the other ignored, and
/// before anything reaches the environment.
///
/// Sabotage: turn the `_ => bail!` arm into `_ => {}`; this goes red.
#[test]
fn ssl_key_and_cert_files_are_given_together_or_not_at_all() {
    for argv in [
        &["--ssl-key-file", "k.pem"][..],
        &["--ssl-cert-file", "c.pem"],
    ] {
        let err = apply_cli_overrides(&server_args(argv))
            .unwrap_err()
            .to_string();
        assert!(err.contains("must be given together"), "{argv:?}: {err}");
    }
}

/// llama.cpp's `*` and `localhost` mean things frink's exact-origin
/// list does not, so both are refused by name; exact origins pass.
///
/// Sabotage: delete the `"localhost"` arm; that row goes red.
#[test]
fn cors_origins_refuse_the_values_llama_cpp_gives_a_special_meaning() {
    for (spec, says) in [
        ("*", "exact origins only"),
        ("http://a.test, localhost", "special value"),
    ] {
        let err = check_cors_origins(spec).unwrap_err().to_string();
        assert!(err.contains(says), "{spec}: {err}");
    }
    check_cors_origins("http://localhost:5173,https://a.test").unwrap();
}

/// `--threads-http -1` (llama.cpp's default) parses despite the dash,
/// and the new switches and the version exist under their llama.cpp
/// names.
///
/// Sabotage: drop `allow_hyphen_values` from `--threads-http`; the
/// first line fails to parse.
#[test]
fn threads_http_metrics_and_version_parse_like_llama_server() {
    assert_eq!(
        server_args(&["--threads-http", "-1"]).threads_http,
        Some(-1)
    );
    assert_eq!(server_args(&["--threads-http", "8"]).threads_http, Some(8));
    assert!(server_args(&["--metrics"]).metrics);
    let hft = rewrite(["frink-server", "-hft", "tok"].map(String::from).to_vec());
    assert_eq!(
        ServerArgs::try_parse_from(hft).unwrap().hf_token.as_deref(),
        Some("tok")
    );
    let err = ServerArgs::built_command()
        .try_get_matches_from(["frink-server", "--version"])
        .unwrap_err();
    assert_eq!(err.kind(), clap::error::ErrorKind::DisplayVersion);
    assert!(err.to_string().starts_with("frink-server "), "{err}");
    let err = ServerArgs::built_command()
        .try_get_matches_from(["frink-server", "--usage"])
        .unwrap_err();
    assert_eq!(err.kind(), clap::error::ErrorKind::DisplayHelp);
}

/// llama-server's spellings of the draft flags (`common/arg.cpp`:
/// `-md`, `--draft`, `--spec-draft-p-min`) reach the variables
/// `server_draft` reads.
#[test]
fn the_draft_flags_lower_to_the_variables_the_drafter_reads() {
    use crate::server_draft::{DRAFT_ENV, DRAFT_MAX_ENV, DRAFT_P_MIN_ENV};
    let args = ServerArgs::try_parse_from(rewrite(
        [
            "frink-server",
            "-md",
            "draft.gguf",
            "--draft",
            "3",
            "--spec-draft-p-min",
            "0.5",
        ]
        .into_iter()
        .map(String::from)
        .collect(),
    ))
    .unwrap();
    apply_cli_overrides(&args).unwrap();
    let read = |k: &str| std::env::var(k).ok();
    let got = (read(DRAFT_ENV), read(DRAFT_MAX_ENV), read(DRAFT_P_MIN_ENV));
    for k in [DRAFT_ENV, DRAFT_MAX_ENV, DRAFT_P_MIN_ENV] {
        // SAFETY: test-only, and no other test reads these variables.
        unsafe { std::env::remove_var(k) };
    }
    assert_eq!(
        got,
        (
            Some("draft.gguf".to_string()),
            Some("3".to_string()),
            Some("0.5".to_string())
        )
    );
}

/// `--spec-type` and the sizes, by llama.cpp's names, reach the variables
/// `server_draft` reads.
#[test]
fn the_ngram_flags_lower_to_the_variables_the_drafters_read() {
    use crate::server_draft::{SPEC_NGRAM_ENV, SPEC_TYPE_ENV};
    let line = "frink-server --spec-type ngram-simple,ngram-map-k4v --spec-default \
                --spec-ngram-simple-size-m 9 --spec-ngram-map-k4v-min-hits 2 \
                --spec-ngram-mod-n-match 16";
    let line = line.split_whitespace().map(String::from).collect();
    let args = ServerArgs::try_parse_from(rewrite(line)).unwrap();
    apply_cli_overrides(&args).unwrap();
    let got = [SPEC_TYPE_ENV, SPEC_NGRAM_ENV].map(|k| {
        let value = std::env::var(k).ok();
        // SAFETY: test-only, and no other test reads these variables.
        unsafe { std::env::remove_var(k) };
        value.unwrap()
    });
    assert_eq!(
        got,
        [
            "ngram-simple,ngram-map-k4v,ngram-mod",
            "simple-size-m=9,map-k4v-min-hits=2,mod-n-match=16"
        ]
    );
}

/// llama.cpp's `--slots` / `--no-slots` pair, its `LLAMA_ARG_ENDPOINT_SLOTS`
/// in both truthy and falsy spellings, and `--spm-infill`, by their
/// llama.cpp names. Parsing only: lowering `--no-slots` would turn the
/// listing off for every HTTP test running beside this one.
///
/// Sabotage: drop `overrides_with` from both spellings; the two are then
/// both set and this goes red.
#[test]
fn the_slots_switch_and_spm_infill_parse_like_llama_server() {
    let pair = |argv: &[&str]| {
        let a = server_args(argv);
        frink_core::argv::flag_pair(a.slots, a.no_slots)
    };
    assert_eq!(pair(&[]), None);
    assert_eq!(pair(&["--slots"]), Some(true));
    assert_eq!(pair(&["--no-slots"]), Some(false));
    assert_eq!(pair(&["--slots", "--no-slots"]), Some(false));
    assert_eq!(pair(&["--no-slots", "--slots"]), Some(true));
    for (value, want) in [("1", Some(true)), ("0", Some(false))] {
        let mut cmd = ServerArgs::command();
        cmd.build();
        let argv = llama_style_argv(&cmd, vec!["frink-server".into()], |k| {
            (k == "LLAMA_ARG_ENDPOINT_SLOTS").then(|| value.to_string())
        })
        .unwrap();
        let a = ServerArgs::try_parse_from(argv).unwrap();
        assert_eq!(
            frink_core::argv::flag_pair(a.slots, a.no_slots),
            want,
            "LLAMA_ARG_ENDPOINT_SLOTS={value}"
        );
    }
    assert!(server_args(&["--spm-infill"]).spm_infill);
    assert!(!server_args(&[]).spm_infill);
}

/// The device path of Inkling 2 (#693), Qwen4 (#1086) and GLM-5.3-Flash
/// (#1100) is Metal's. On a Metal
/// build `-ngl all` and `-dev metal` are served; without Metal an explicit
/// offload is refused, as `frink run` refuses it; `-dev` naming CUDA,
/// ROCm or Vulkan is refused on every build; no ask or `-ngl 0` runs on
/// the host. Every other architecture is untouched by this check.
///
/// Sabotage: make `refuse_offload_the_engine_cannot_do` return `Ok(())`
/// first, and the refused cases go red.
#[test]
fn an_offload_a_metal_only_engine_cannot_do_is_refused() {
    let ask = |layers, device| OffloadAsk {
        layers,
        device,
        mmproj_offload: None,
    };
    for arch in [
        "inkling2",
        "inkling2_loop",
        frink_models::QWEN4EXP_ARCH,
        frink_models::GLM5_NEXT_ARCH,
        frink_models::ZAYA1_ARCH,
        frink_models::METIS16_ARCH,
        "rwkv7",
        "arwkv7",
        frink_models::DEEPSEEK4_ARCH,
    ] {
        for metal_build in [false, true] {
            let mut refused = vec![
                ask(None, Some(OffloadDevice::Cuda)),
                ask(Some(GpuLayers::Auto), Some(OffloadDevice::Vulkan)),
                ask(Some(GpuLayers::All), Some(OffloadDevice::Rocm)),
            ];
            let mut served = vec![
                ask(None, None),
                ask(Some(GpuLayers::Count(0)), None),
                ask(Some(GpuLayers::Auto), None),
                ask(Some(GpuLayers::Count(0)), Some(OffloadDevice::Metal)),
                ask(Some(GpuLayers::Count(0)), Some(OffloadDevice::Cuda)),
                ask(None, Some(OffloadDevice::Cpu)),
            ];
            let metal_asks = [
                ask(Some(GpuLayers::Count(99)), None),
                ask(Some(GpuLayers::All), None),
                ask(None, Some(OffloadDevice::Metal)),
            ];
            if metal_build {
                served.extend(metal_asks);
            } else {
                refused.extend(metal_asks);
            }
            for a in refused {
                let err = refuse_offload_the_engine_cannot_do(arch, a, metal_build)
                    .expect_err(&format!("{arch} {a:?} metal={metal_build} must be refused"));
                assert!(err.to_string().contains("-ngl 0"), "{err}");
            }
            for a in served {
                refuse_offload_the_engine_cannot_do(arch, a, metal_build)
                    .unwrap_or_else(|e| panic!("{arch} {a:?} metal={metal_build} is served: {e}"));
            }
        }
    }
    refuse_offload_the_engine_cannot_do("llama", ask(None, Some(OffloadDevice::Cuda)), false)
        .expect("other architectures are not this check's business");
}

/// A host-only engine has no device path: an explicit ask is refused
/// on every build, and no ask (or `-ngl 0`) runs on the host.
#[test]
fn any_offload_of_a_host_only_engine_is_refused() {
    for arch in [
        frink_models::DEEPSEEK41_ARCH,
        frink_models::NEMOCHONK_ARCH,
        "rwkv6",
        "rwkv6qwen2",
    ] {
        assert!(frink_models::is_host_only_arch(arch));
        refuses_every_offload(arch);
    }
}

fn refuses_every_offload(arch: &str) {
    let ask = |layers, device| OffloadAsk {
        layers,
        device,
        mmproj_offload: None,
    };
    for metal_build in [false, true] {
        for a in [
            ask(Some(GpuLayers::All), None),
            ask(Some(GpuLayers::Count(1)), None),
            ask(None, Some(OffloadDevice::Metal)),
            ask(Some(GpuLayers::Auto), Some(OffloadDevice::Cuda)),
        ] {
            let err = refuse_offload_the_engine_cannot_do(arch, a, metal_build)
                .expect_err(&format!("{a:?} must be refused"));
            assert!(err.to_string().contains("-ngl 0"), "{err}");
        }
        for a in [
            ask(None, None),
            ask(Some(GpuLayers::Auto), None),
            ask(Some(GpuLayers::Count(0)), Some(OffloadDevice::Metal)),
            ask(None, Some(OffloadDevice::Cpu)),
        ] {
            refuse_offload_the_engine_cannot_do(arch, a, metal_build)
                .unwrap_or_else(|e| panic!("{a:?} runs on the host: {e}"));
        }
    }
}

/// `--mmproj-offload` and its variable: on unless turned off, the last
/// of the pair wins, and `LLAMA_ARG_MMPROJ_OFFLOAD=0` (or the `NO_`
/// spelling) turns it off unless the command line turns it back on, as
/// llama.cpp applies a variable before the command line.
#[test]
fn mmproj_offload_reads_its_flags_then_its_variable() {
    let with_env = |argv: &[&str], var: Option<(&str, &str)>| {
        let mut cmd = ServerArgs::command();
        cmd.build();
        let argv: Vec<String> = std::iter::once("frink-server")
            .chain(argv.iter().copied())
            .map(String::from)
            .collect();
        let argv = llama_style_argv(&cmd, argv, |k| {
            var.filter(|(name, _)| *name == k)
                .map(|(_, v)| v.to_string())
        })
        .unwrap();
        mmproj_offload(&ServerArgs::try_parse_from(argv).unwrap())
    };
    assert_eq!(with_env(&[], None), None);
    assert_eq!(with_env(&["--no-mmproj-offload"], None), Some(false));
    assert_eq!(with_env(&["--mmproj-offload"], None), Some(true));
    assert_eq!(
        with_env(&["--mmproj-offload", "--no-mmproj-offload"], None),
        Some(false)
    );
    let off = Some(("LLAMA_ARG_MMPROJ_OFFLOAD", "0"));
    assert_eq!(with_env(&[], off), Some(false));
    assert_eq!(with_env(&["--mmproj-offload"], off), Some(true));
    assert_eq!(
        with_env(&[], Some(("LLAMA_ARG_NO_MMPROJ_OFFLOAD", "1"))),
        Some(false)
    );
    assert_eq!(
        with_env(&[], Some(("LLAMA_ARG_MMPROJ_OFFLOAD", "on"))),
        Some(true)
    );
}

/// llama-server takes a list of keys, repeats the flag and adds a file
/// to it (`common/arg.cpp`); a file holding no key is refused.
#[test]
fn api_keys_add_up_across_flags_and_files() {
    let file = std::env::temp_dir().join(format!("frink-api-keys-{}", std::process::id()));
    std::fs::write(&file, "# team\nthree\nfour,five\n").unwrap();
    let a = ServerArgs::try_parse_from(rewrite(
        [
            "frink-server",
            "--api-key",
            "one,two",
            "--api-key",
            "six",
            "--api-key-file",
        ]
        .map(String::from)
        .into_iter()
        .chain([file.display().to_string()])
        .chain(["--api-key-max-priority".into(), "-1,2,,4,5".into()])
        .collect(),
    ))
    .unwrap();
    let row = api_key_row(&a.api_key, &a.api_key_file).unwrap().unwrap();
    assert_eq!(a.api_key_max_priority.as_deref(), Some("-1,2,,4,5"));
    let ring = crate::api_keys::KeyRing::parse(Some(&row), a.api_key_max_priority.as_deref())
        .unwrap()
        .unwrap();
    assert_eq!(ring.len(), 5);
    let cap = crate::api_keys::PriorityCap::at;
    for (key, want) in [
        ("one", cap(-1)),
        ("two", cap(2)),
        ("six", crate::api_keys::PriorityCap::NONE),
        ("three", cap(4)),
        ("four,five", cap(5)),
    ] {
        assert_eq!(ring.cap_of(key), Some(want), "{key}");
    }

    std::fs::write(&file, "# nothing\n\n").unwrap();
    let empty = api_key_row(&[], std::slice::from_ref(&file));
    std::fs::remove_file(&file).unwrap();
    assert!(empty.unwrap_err().to_string().contains("is empty"));
    assert_eq!(api_key_row(&[], &[]).unwrap(), None);
}
