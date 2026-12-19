//! `frink layer-divergence --backend metal` reads the K and V the Metal
//! run computed.
//!
//! A fused Metal prefill keeps them on the device. The tool pulled them
//! into a fresh set of caches, which are another sequence's, so nothing
//! arrived and every such model ended in "holding positions with zero
//! magnitude": the diagnostic could not look at the kernels it is for.

#![cfg(feature = "metal")]

use std::process::Command;

/// Models a fused prefill serves whole, small enough to run twice.
const FUSED: [&str; 2] = ["mistral3_tiny", "olmo2_tiny"];

#[test]
fn a_model_whose_kv_stays_on_the_device_is_compared() {
    for name in FUSED {
        let model = format!(
            "{}/../frink-models/tests/fixtures/{name}.gguf",
            env!("CARGO_MANIFEST_DIR")
        );
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_frink"));
        for switch in frink_models::offload::SWITCHES {
            cmd.env_remove(switch);
        }
        let out = cmd
            .env("FRINK_QUIET", "1")
            .args(["layer-divergence", "-m", &model, "--backend", "metal"])
            .arg("--allow-multiple-instances")
            .output()
            .expect("running frink");
        let (stdout, stderr) = (
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        assert!(out.status.success(), "{name}: {stdout}{stderr}");
        assert!(stdout.contains("OK: every layer"), "{name}: {stdout}");
    }
}
