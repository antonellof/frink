//! `frink parity` on Metal attends where `frink run -ngl 99` does (#1163).
//!
//! It set `FRINK_METAL` alone, and Metal attention had to be asked for by
//! another switch, so its verdicts were partly about host attention: the
//! decode steps of a model with a sliding window, and all of Gemma 4. The line read here is what the kernels
//! noted, not what the switches say.
//!
//! The reference is a script that answers zeros: the verdict is WRONG, and
//! these tests are not about it.
#![cfg(all(feature = "metal", target_os = "macos"))]

use std::os::unix::fs::PermissionsExt;
use std::process::Command;

fn attended((fixture, vocab): (&str, usize), attn: Option<&str>) -> Vec<String> {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("parity-attention-{fixture}-{attn:?}"));
    std::fs::create_dir_all(&dir).unwrap();
    let dumper = dir.join("zeros.sh");
    let script = format!(
        "#!/bin/sh\nhead -c $(({} * ${{LLAMA_LOGITS_DECODE_STEPS:-1}})) /dev/zero > \"$2\"\n",
        4 * vocab
    );
    std::fs::write(&dumper, script).unwrap();
    std::fs::set_permissions(&dumper, PermissionsExt::from_mode(0o755)).unwrap();
    let model = format!(
        "{}/../frink-models/tests/fixtures/{fixture}.gguf",
        env!("CARGO_MANIFEST_DIR")
    );
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_frink"));
    for switch in frink_models::offload::SWITCHES {
        cmd.env_remove(switch);
    }
    cmd.args([
        "parity",
        "--allow-multiple-instances",
        "--decode-steps",
        "4",
    ])
    .args(["--tokens", "1,2,3,4,5,6,7,8,9", "-m", &model, "--dumper"])
    .arg(&dumper)
    .env("FRINK_METAL", "1");
    if let Some(v) = attn {
        cmd.env("FRINK_METAL_ATTN", v);
    }
    let out = cmd.output().expect("running frink parity");
    let text = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<String> = text
        .lines()
        .filter_map(|l| l.strip_prefix("frink's attention over "))
        .map(str::to_string)
        .collect();
    assert_eq!(
        lines.len(),
        2,
        "{text}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    lines
}

/// The generic decoder on a file with a sliding window, which only the
/// switched stack attends for on the GPU (`Decoder::device_attention_layer`
/// takes the layers without one whatever the switch says), and Gemma 4's
/// own engine. Each with its vocabulary's size.
const MODELS: [(&str, usize); 2] = [("gemma3_text_tiny", 48), ("gemma4_tiny", 48)];

/// Sabotage: drop `None` from `frink_metal::attn::attn_setting`.
#[test]
#[ignore = "needs Metal"]
fn parity_attends_on_the_gpu() {
    for model in MODELS {
        assert_eq!(
            attended(model, None),
            [
                "the prompt: on the GPU",
                "the prompt and the decode steps: on the GPU"
            ],
            "{model:?}"
        );
    }
}

/// The ablation holds, and the report says it.
#[test]
#[ignore = "needs Metal"]
fn parity_says_when_attention_ran_on_the_host() {
    for model in MODELS {
        let lines = attended(model, Some("0"));
        assert!(lines[1].ends_with("on the CPU"), "{model:?}: {lines:?}");
    }
}
