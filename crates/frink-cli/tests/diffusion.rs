//! `frink diffusion` against what `llama-diffusion-cli` prints for the same
//! arguments: template, BOS, tokenizer, loop and detokenizer. The golden is
//! `tools/oracle/goldens.py`'s `DIFFUSION_COMMANDS`, run by CI at the pin.

use std::process::Command;

/// A file of `frink-models`' fixtures, read and not included: a published
/// crate has no neighbours.
fn fixture(name: &str) -> String {
    format!(
        "{}/../frink-models/tests/fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    )
}

/// What `frink <command>` prints, or its error.
fn frink(command: &[&str], fixture: &str, args: &[&str]) -> Result<String, String> {
    frink_says(command, fixture, args).map(|(answer, _)| answer)
}

/// And what it says on stderr.
fn frink_says(command: &[&str], fixture: &str, args: &[&str]) -> Result<(String, String), String> {
    let model = self::fixture(&format!("{fixture}_tiny.gguf"));
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_frink"));
    for switch in frink_models::offload::SWITCHES {
        cmd.env_remove(switch);
    }
    let out = cmd
        .env("FRINK_QUIET", "1")
        .arg("--allow-multiple-instances")
        .args(command)
        .args(["-m", &model])
        .args(args)
        .output()
        .expect("running frink");
    let said = String::from_utf8_lossy(&out.stderr).into_owned();
    if !out.status.success() {
        return Err(said);
    }
    let text = String::from_utf8(out.stdout).expect("text");
    let answer = text.strip_suffix('\n').expect("a last line").to_string();
    Ok((answer, said))
}

fn diffusion(args: &[&str]) -> Result<String, String> {
    frink(&["diffusion"], "llada_text", args)
}

#[test]
fn every_command_prints_what_llama_diffusion_cli_prints() {
    let golden = std::fs::read_to_string(fixture("diffusion/commands.json")).expect("the golden");
    let cases: serde_json::Value = serde_json::from_str(&golden).expect("its JSON");
    let cases = cases.as_array().expect("a list");
    assert_eq!(cases.len(), 5);
    for case in cases {
        let args: Vec<&str> = case["args"]
            .as_array()
            .expect("arguments")
            .iter()
            .map(|a| a.as_str().expect("an argument"))
            .collect();
        let got = diffusion(&args).unwrap_or_else(|e| panic!("{args:?}: {e}"));
        assert_eq!(got, case["answer"].as_str().expect("an answer"), "{args:?}");
    }
}

#[test]
fn what_llama_cpp_drops_or_aborts_on_is_refused() {
    let eps = ["-p", "x", "--diffusion-eps", "0.001"];
    for (args, why) in [
        (vec!["-p", "x"], "exactly one of --diffusion-eps"),
        (
            [&eps[..], &["--diffusion-block-length", "8"]].concat(),
            "exactly one of",
        ),
        (
            [&eps[..], &["--diffusion-alg-temp", "0.5"]].concat(),
            "--diffusion-alg-temp 0.5",
        ),
        (
            [&eps[..], &["--diffusion-cfg-scale", "2"]].concat(),
            "--diffusion-cfg-scale 2",
        ),
        (
            [&eps[..], &["--diffusion-algorithm", "5"]].concat(),
            "it is 0 to 4",
        ),
        ([&eps[..], &["-ub", "4096"]].concat(), "over -b 2048"),
        ([&eps[..], &["-ub", "8"]].concat(), "leaves no room"),
        ([&eps[..], &["-c", "8"]].concat(), "and the context 8"),
        ([&eps[..], &["-ngl", "99"]].concat(), "on the CPU only"),
        ([&eps[..], &["-ngl", "all"]].concat(), "on the CPU only"),
        ([&eps[..], &["-dev", "metal"]].concat(), "on the CPU only"),
        (
            vec!["-p", "x", "-ub", "64", "--diffusion-block-length", "24"],
            "not a multiple of the block length 24",
        ),
        (
            vec![
                "-p",
                "x",
                "-ub",
                "64",
                "--diffusion-block-length",
                "16",
                "--diffusion-steps",
                "6",
            ],
            "cannot be shared equally among 4 blocks",
        ),
    ] {
        let err = diffusion(&args).expect_err(why);
        assert!(err.contains(why), "{args:?}: {err}");
    }
}

/// On every build, one with Metal too: these models have no GPU path, the
/// command says once where it runs, and no flag that leaves the place open
/// changes the answer.
#[test]
fn the_default_runs_on_the_cpu_and_says_so_once() {
    let base = [
        "-p",
        "x",
        "-s",
        "1",
        "-ub",
        "64",
        "--diffusion-eps",
        "0.001",
    ];
    let run = |more: &[&str]| {
        let args = [&base[..], &["--diffusion-steps", "8"], more].concat();
        frink_says(&["diffusion"], "llada_text", &args).expect("a run")
    };
    let (answer, said) = run(&["-ngl", "0"]);
    assert_eq!(said.matches("on the CPU").count(), 1, "{said}");
    for more in [
        &[][..],
        &["-ngl", "auto"],
        &["-dev", "auto"],
        &["-dev", "none"],
    ] {
        let (got, said) = run(more);
        assert_eq!(got, answer, "{more:?}");
        assert_eq!(said.matches("on the CPU").count(), 1, "{more:?}: {said}");
    }
}

/// llama-completion runs these files and writes text that means nothing: each
/// token it decodes sees none before it. Frink names the command that runs
/// them, and that command names what it runs.
#[test]
fn each_command_sends_the_others_models_away() {
    for fixture in ["llada_text", "dream"] {
        let err = frink(&["run"], fixture, &["-p", "x", "-n", "1", "--no-cnv"]).unwrap_err();
        assert!(err.contains("frink diffusion"), "{fixture}: {err}");
    }
    let args = ["-p", "x", "--diffusion-eps", "0.001"];
    let err = frink(&["diffusion"], "qwen2moe", &args).unwrap_err();
    assert!(err.contains("dream, llada"), "{err}");
}
