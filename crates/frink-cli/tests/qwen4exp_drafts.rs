//! `frink run` drafting for a Qwen4: its own MTP head, the head's own file
//! and the n-gram types, each the answer of a run without them, and by name
//! the drafts that engine does not run.

use std::process::Command;

fn fixture(name: &str) -> String {
    let dir = env!("CARGO_MANIFEST_DIR");
    format!("{dir}/../frink-models/tests/fixtures/{name}_tiny.gguf")
}

/// What it said on stdout, or why it failed, and all of stderr.
fn run(draft: &[&str], prompt: &str) -> (Result<String, ()>, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_frink"));
    for switch in frink_models::offload::SWITCHES {
        cmd.env_remove(switch);
    }
    let out = cmd
        .args(["--allow-multiple-instances", "-dev", "none", "--no-cnv"])
        .args(["-m", &fixture("qwen4exp_mtp"), "-p", prompt])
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

#[test]
fn a_drafted_answer_is_the_answer() {
    let alone = fixture("qwen4exp_mtp_alone");
    let ngram = "--spec-type ngram-simple --spec-ngram-simple-size-n 1 \
                 --spec-ngram-simple-size-m 3";
    let ngram: Vec<&str> = ngram.split_whitespace().collect();
    let prompts = ["hi", "a b c", "hello there", "zz zz zz", "one"];
    let plain = prompts.map(|prompt| run(&[], prompt).0.expect("runs"));
    // The n-grams of a random model's answer are rarely right.
    for (draft, some_right) in [
        (&["--mtp"][..], true),
        (&["-md", &alone], true),
        (&ngram, false),
    ] {
        let (mut kept, mut drafted) = (0, 0);
        for (prompt, plain) in prompts.iter().zip(&plain) {
            let (text, stderr) = run(draft, prompt);
            assert_eq!(text.as_ref(), Ok(plain), "{draft:?} {prompt}: {stderr}");
            let (a, d) = accepted(&stderr);
            (kept, drafted) = (kept + a, drafted + d);
        }
        assert!(drafted > 0, "{draft:?} drafted nothing");
        assert!(kept > 0 || !some_right, "{draft:?}: no draft was accepted");
    }
}

#[test]
fn what_does_not_draft_for_a_qwen4_is_refused_by_name() {
    let (plain, dflash) = (fixture("qwen4exp"), fixture("dflash2_draft"));
    for (draft, why) in [
        (["-md", &plain], "draft-simple is not implemented"),
        (["-md", &dflash], "draft-dflash is not implemented"),
    ] {
        let (text, stderr) = run(&draft, "hi");
        assert!(text.is_err() && stderr.contains(why), "{stderr}");
    }
}
