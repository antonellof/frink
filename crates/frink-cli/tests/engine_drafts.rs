//! `frink run` drafting on the dedicated engines that do: a Qwen4 with its
//! own MTP head or the head's own file, a Gemma 4 with its assistant, and
//! both with the n-gram types. Each is the answer of a run without them, and
//! the drafts an engine does not run are refused by name.

use std::process::Command;

fn fixture(name: &str) -> String {
    let dir = env!("CARGO_MANIFEST_DIR");
    format!("{dir}/../frink-models/tests/fixtures/{name}_tiny.gguf")
}

/// What it said on stdout, or why it failed, and all of stderr.
fn run(model: &str, draft: &[&str], prompt: &str) -> (Result<String, ()>, String) {
    run_on(&["-dev", "none"], model, draft, prompt)
}

fn run_on(
    device: &[&str],
    model: &str,
    draft: &[&str],
    prompt: &str,
) -> (Result<String, ()>, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_frink"));
    for switch in frink_models::offload::SWITCHES {
        cmd.env_remove(switch);
    }
    let out = cmd
        .args(["--allow-multiple-instances", "--no-cnv"])
        .args(device)
        .args(["-m", &fixture(model), "-p", prompt])
        .args(["-n", "32", "--temp", "0", "--ignore-eos"])
        .args(draft)
        .output()
        .expect("running frink");
    let stderr = String::from_utf8(out.stderr).unwrap();
    let stdout = String::from_utf8(out.stdout).unwrap();
    (out.status.success().then_some(stdout).ok_or(()), stderr)
}

/// The `A` and `D` of `accepted A of D drafted`.
fn accepted(stderr: &str) -> (usize, usize) {
    let line = stderr.split("accepted ").nth(1).unwrap_or_default();
    let mut numbers = line.split(' ').step_by(2).map(|n| n.parse().unwrap_or(0));
    let mut next = || numbers.next().unwrap_or(0);
    (next(), next())
}

const NGRAM: [&str; 6] = [
    "--spec-type",
    "ngram-simple",
    "--spec-ngram-simple-size-n",
    "1",
    "--spec-ngram-simple-size-m",
    "3",
];

/// Each of `drafts`, and whether some of its drafts must be right. The
/// n-grams of a random model's answer are rarely.
fn assert_drafted_is_plain(model: &str, drafts: &[(&[&str], bool)]) {
    let prompts = ["hi", "a b c", "hello there", "zz zz zz", "one", "b"];
    let plain = prompts.map(|prompt| run(model, &[], prompt).0.expect("runs"));
    for &(draft, some_right) in drafts {
        let (mut kept, mut drafted) = (0, 0);
        for (prompt, plain) in prompts.iter().zip(&plain) {
            let (text, stderr) = run(model, draft, prompt);
            assert_eq!(text.as_ref(), Ok(plain), "{draft:?} {prompt}: {stderr}");
            let (a, d) = accepted(&stderr);
            (kept, drafted) = (kept + a, drafted + d);
        }
        assert!(drafted > 0, "{draft:?} drafted nothing");
        assert!(kept > 0 || !some_right, "{draft:?}: no draft was accepted");
    }
}

#[test]
fn a_drafted_answer_is_the_answer() {
    let alone = fixture("qwen4exp_mtp_alone");
    let drafts: [(&[&str], bool); 3] = [
        (&["--mtp"], true),
        (&["-md", &alone], true),
        (&NGRAM, false),
    ];
    assert_drafted_is_plain("qwen4exp_mtp", &drafts);
}

#[test]
fn a_gemma4_drafts_with_its_assistant() {
    let assistant = fixture("gemma4_assistant");
    let drafts: [(&[&str], bool); 2] = [
        (&["-md", &assistant, "--spec-type", "draft-mtp"], true),
        (&NGRAM, false),
    ];
    assert_drafted_is_plain("gemma4", &drafts);
}

#[test]
fn a_gemma3n_drafts_with_the_ngram_types_alone() {
    assert_drafted_is_plain("gemma3n", &[(&NGRAM, false)]);
    let assistant = fixture("gemma4_assistant");
    let why = "llama.cpp has no drafter for a Gemma 3n";
    for draft in [
        &["-md", &assistant, "--spec-type", "draft-mtp"][..],
        &["--mtp"],
    ] {
        let (text, stderr) = run("gemma3n", draft, "hi");
        assert!(text.is_err() && stderr.contains(why), "{stderr}");
    }
}

#[test]
fn what_does_not_draft_for_a_gemma4_is_refused_by_name() {
    let [assistant, plain, head] = ["gemma4_assistant", "gemma4", "qwen35_mtp"].map(fixture);
    for (draft, why) in [
        (&["-md", &assistant][..], "add --spec-type draft-mtp"),
        (&["-md", &plain], "draft-simple is not implemented"),
        (&["--mtp"], "its drafter is a gemma4-assistant file"),
        (&["-md", &head], "this one is \"qwen35\""),
    ] {
        let (text, stderr) = run("gemma4", draft, "hi");
        assert!(text.is_err() && stderr.contains(why), "{stderr}");
    }
    // Alone it has nothing to read.
    let (text, stderr) = run("gemma4_assistant", &[], "hi");
    let why = "pass it as -md with its target";
    assert!(text.is_err() && stderr.contains(why), "{stderr}");
}

#[test]
fn what_does_not_draft_for_a_qwen4_is_refused_by_name() {
    let (plain, dflash) = (fixture("qwen4exp"), fixture("dflash2_draft"));
    for (draft, why) in [
        (["-md", &plain], "draft-simple is not implemented"),
        (["-md", &dflash], "draft-dflash is not implemented"),
    ] {
        let (text, stderr) = run("qwen4exp_mtp", &draft, "hi");
        assert!(text.is_err() && stderr.contains(why), "{stderr}");
    }
}

/// A Gemma 4 on Metal is not drafted for, whatever its matrices are stored
/// as, and the refusal's two ways out are ways out. An F32 file used to be
/// drafted for: its prompt was not a batch there (#1192). So was one
/// without `attn_v`, which ran on the host (#1198).
#[cfg(feature = "metal")]
#[test]
#[ignore = "needs Metal"]
fn a_gemma4_on_metal_is_not_drafted_for() {
    let assistant = fixture("gemma4_assistant");
    let mtp: &[&str] = &["-md", &assistant, "--spec-type", "draft-mtp"];
    let metal = ["-ngl", "99"];
    for file in ["gemma4", "gemma4_kv_as_v"] {
        for draft in [mtp, &NGRAM] {
            let (text, stderr) = run_on(&metal, file, draft, "hi");
            let why = "Run it with -ngl 0, or without the draft";
            assert!(text.is_err() && stderr.contains(why), "{file}: {stderr}");
            let (text, stderr) = run_on(&["-ngl", "0"], file, draft, "hi");
            assert!(text.is_ok(), "{file}: {stderr}");
        }
        let (text, stderr) = run_on(&metal, file, &[], "hi");
        assert!(text.is_ok(), "{file}: {stderr}");
    }
}

/// Nor is a Gemma 3n, whose layers run on the same stacks.
#[cfg(feature = "metal")]
#[test]
#[ignore = "needs Metal"]
fn a_gemma3n_on_metal_is_not_drafted_for() {
    let (text, stderr) = run_on(&["-ngl", "99"], "gemma3n", &NGRAM, "hi");
    let why = "a Gemma 3n on Metal is not drafted for yet";
    assert!(text.is_err() && stderr.contains(why), "{stderr}");
    let (text, stderr) = run_on(&["-ngl", "99"], "gemma3n", &[], "hi");
    assert!(text.is_ok(), "{stderr}");
}
