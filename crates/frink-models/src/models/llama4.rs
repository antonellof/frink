//! `llama4` (Llama 4 Scout / Maverick): `src/models/llama4.cpp` at the
//! pinned commit.
//!
//! - **A CHUNKED window with literals** (`:8-24`). Unless the file
//!   declares a window of zero, `swa_type = CHUNKED`, `n_swa = 8192`
//!   whatever the file says, a period-4 pattern (3 chunked, 1 full),
//!   the sliding layers' RoPE base and scale seeded from the model's,
//!   and a LITERAL attention temperature (scale 0.1, floor 8192 and
//!   offset 1) on the unrotated layers (`:15-17,175-176`). A declared zero
//!   takes the all-RoPE branch (`:8-11`), refused by name until it is
//!   served (`crate::chunked_swa`, #842).
//! - **`attention.rope_pattern`** (`:30` at `752103e9`): a file whose
//!   pattern is not the window branch's default is refused by name
//!   ([`load_checks`], #842).
//! - **No RoPE on the full layer of each period** (`:145-146`, the
//!   default step 4), on the chunked branch ([`rope_layers`]).
//! - **Interleaved MoE**: `interleave_moe_layer_step` is REQUIRED
//!   (`:6`) and the loader creates experts on `(i + 1) % step == 0`
//!   only (`:49-51,64`), which frink honours.
//! - **Routing**: the SIGMOID literal with `norm_w = false`
//!   (`:228-230`), and the routing weight multiplied into the expert's
//!   INPUT (`llama-graph.cpp:1947,2086-2090`).
//! - **Weightless Q/K norm** on every model but the 128-expert one
//!   (`:43`, [`weightless_qk_norm`]).
//!
//! Evidence: `tests/llama4_graphs.rs`, against libllama.
//!
//! # Evidence notes: `llama4`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/llama4_graphs.rs: `llama4` (Llama 4 Scout 17B-16E, Maverick
//! 17B-128E), NEW CODE on the CHUNKED window: `llama4.cpp:13-14`
//! set `LLAMA_SWA_TYPE_CHUNKED` at a literal 8192 on the branch
//! every export takes, and `llama-hparams.h:419-425` mask every key
//! before the query's own chunk, so a query at `p` sees `p % 8192 +
//! 1` positions where a sliding layer sees a constant. One graph of
//! 140 sets the type (`crate::chunked_swa`); the row's other three
//! facts each landed on a seam that existed with a per-layer gate:
//! the literal temperature 0.1 / 8192 / 1.0 on the layers that do
//! NOT rotate (`:15-17,175-176`, `attn_temperature::
//! LITERAL_ATTN_TEMPERATURE`), a weightless per-head RMS on Q and K
//! AFTER RoPE on the layers that do, for every expert count but 128
//! (`:43,182-188`, `crate::weightless_qk_norm`), and the interleave
//! step the TENSOR LOADER honours (`:64`, unlike ERNIE's,
//! `moe_interleave::INTERLEAVE_STEP_HONOURED_BY_LOADER`) with a
//! shared expert at `n_ff_exp` on the MoE layers, SIGMOID from a
//! literal with `norm_w = false` (`:228-230`). A declared window of
//! ZERO (`:8-11`, the converter's spelling for an all-full-attention
//! MobileLLM) is refused by name (libllama aborted on it until
//! `752103e9`; serving it is #842), and zero experts because `:49-51`
//! throw.
//! Two fixtures: 16 experts at step 2 and 128 experts at step 1
//! with a separate `output.weight` (no QK norm).

use super::facts::{ArchFacts, HparamRules, MoeFacts, ScalingFacts, SwaFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::capability::SwaPattern;
use crate::rope_layers::{NoRopePhase, RopeLayers};
use frink_gguf::{GgufValue, TensorSource};
use frink_moe::GatingFunction;

/// `llama4.cpp:145-146`: with the chunked window, the default step's
/// last layer of each period rotates nothing; without one (the zero
/// branch, refused), every layer rotates.
pub fn rope_layers(_arch: &str, _n_layers: usize, has_window: bool, _dense: usize) -> RopeLayers {
    if has_window {
        crate::rope_layers::default_no_rope_every(NoRopePhase::LastOfPeriod)
    } else {
        RopeLayers::All
    }
}

/// `llama4.cpp:43`: every Llama 4 but Maverick (128 experts).
pub fn weightless_qk_norm(
    _arch: &str,
    n_experts: usize,
) -> crate::weightless_qk_norm::WeightlessQkNorm {
    if n_experts != 128 {
        crate::weightless_qk_norm::WeightlessQkNorm::AfterRopeOnRotating
    } else {
        crate::weightless_qk_norm::WeightlessQkNorm::Off
    }
}

/// `llama4.cpp:30` at `752103e9` reads `attention.rope_pattern` with
/// `get_key_or_arr` (a scalar for every layer, or an array of exactly
/// `n_layer()` flags; any other length throws), over the default of
/// `:26-28`. frink does not honour the key yet (#842):
/// the NoPE layers decide where the literal temperature applies and
/// whether it is built at all (`:126-134`). So a file whose pattern is
/// not the default the window branch gives is refused by name, and a
/// file that restates the default (what `conversion/base.py:2091-2097`
/// writes for Scout and Maverick) loads.
fn load_checks(file: &dyn TensorSource, arch: &str, n_layers: usize) -> Option<String> {
    let key = format!("{arch}.attention.rope_pattern");
    let value = file.metadata(&key)?;
    let flags: Vec<bool> = match value {
        GgufValue::Array(items) => {
            if items.len() != n_layers {
                return Some(format!(
                    "`{key}` has {} entries for {n_layers} layers: llama4.cpp:30 reads it with \
                     `get_key_or_arr`, which throws on a wrong length \
                     (llama-model-loader.cpp:485-487)",
                    items.len()
                ));
            }
            let mut out = Vec::with_capacity(items.len());
            for v in items {
                match v.as_bool().or_else(|| v.as_u64().map(|n| n != 0)) {
                    Some(b) => out.push(b),
                    None => return Some(format!("`{key}` holds a {v:?}, not a flag")),
                }
            }
            out
        }
        v => match v.as_bool().or_else(|| v.as_u64().map(|n| n != 0)) {
            Some(b) => vec![b; n_layers],
            None => return Some(format!("`{key}` is a {v:?}, not a flag")),
        },
    };
    // `:8-11`: a declared zero window rotates every layer; any other
    // file is on the chunked branch, which rotates all but the last
    // layer of each period of 4 (`:26-28`).
    let zero_window = file
        .metadata_u64(&format!("{arch}.attention.sliding_window"))
        .is_some_and(|w| w == 0);
    let default = |il: usize| zero_window || !(il + 1).is_multiple_of(4);
    let first = flags
        .iter()
        .enumerate()
        .find(|&(il, &f)| f != default(il))?;
    Some(format!(
        "`{key}` says layer {} {} RoPE where llama4.cpp:26-28's default it does not; \
         llama.cpp honours the file's pattern (llama4.cpp:30,153) and frink does not yet, \
         so it stops rather than rotate and scale the wrong layers",
        first.0,
        if *first.1 { "uses" } else { "skips" },
    ))
}

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        gating_literal: Some(GatingFunction::Sigmoid),
        no_topk_renormalize: true,
        routed_weight_before_ffn: true,
        interleave_step_honoured: Some("src/models/llama4.cpp:6,49-51,64"),
        ..ArchFacts::DEFAULT.moe
    },
    swa: SwaFacts {
        pattern_key_read: crate::swa_layers::PatternKeyRead::ArrayThenScalar,
        default_layout: Some(SwaPattern {
            period: 4,
            dense_first: false,
        }),
        rope_base_follows_model: true,
        rope_scale_follows_model: true,
        chunked: Some((8192, "src/models/llama4.cpp:5-21")),
        ..ArchFacts::DEFAULT.swa
    },
    scaling: ScalingFacts {
        attn_temperature_literal: Some(crate::attn_temperature::LLAMA4),
        rope_factors: crate::rope_factors::RopeFactors::Applied(
            crate::rope_factors::FactorTensors::Freqs,
            "llama4.cpp:73,155-169",
        ),
        ..ArchFacts::DEFAULT.scaling
    },
    rules: HparamRules {
        rope_layers,
        weightless_qk_norm,
        load_checks,
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["llama4"],
    source: "src/models/llama4.cpp",
    // Llama 4 (Scout, Maverick): was a `DedicatedOnly` refusal on
    // an engine that never existed, audited now on
    // tests/llama4_graphs.rs. The chunked window is
    // `crate::chunked_swa`, the literal temperature on the unrotated
    // layers `attn_temperature::LITERAL_ATTN_TEMPERATURE`, the
    // weightless post-RoPE QK norm `crate::weightless_qk_norm`, the
    // honoured interleave step `moe_interleave::
    // INTERLEAVE_STEP_HONOURED_BY_LOADER`. NORM RoPE:
    // llama-model.cpp's `LLM_ARCH_LLAMA4` sits in the NORM group,
    // pinned by `tests/rope_layout.rs`.
    profile: ArchProfile::gqa_norm("llama4"),
    facts: FACTS,
    evidence: Some("tests/llama4_graphs.rs: fixtures against libllama's logits"),
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;

    fn file(pattern: Option<GgufValue>, window: Option<u32>) -> StubSource {
        let mut f = StubSource::with_tensors(&[]);
        if let Some(p) = pattern {
            f = f.with_key("llama4.attention.rope_pattern", p);
        }
        if let Some(w) = window {
            f = f.with_key("llama4.attention.sliding_window", GgufValue::U32(w));
        }
        f
    }

    fn flags(v: &[bool]) -> GgufValue {
        GgufValue::Array(v.iter().map(|&b| GgufValue::Bool(b)).collect())
    }

    /// llama.cpp `752103e9` honours `attention.rope_pattern` on `llama4`
    /// (`llama4.cpp:30`); frink does not yet. The file that restates the
    /// default loads, and every other answer stops, so no file is
    /// rotated on frink's default where libllama reads the file's.
    #[test]
    fn a_rope_pattern_other_than_the_default_is_refused() {
        let default = [true, true, true, false, true, true, true, false];
        assert_eq!(load_checks(&file(None, None), "llama4", 8), None);
        assert_eq!(
            load_checks(&file(Some(flags(&default)), None), "llama4", 8),
            None
        );
        // The converter's all-RoPE spelling, on the zero-window branch,
        // is that branch's default.
        assert_eq!(
            load_checks(&file(Some(GgufValue::U32(1)), Some(0)), "llama4", 8),
            None
        );
        for (f, want) in [
            (file(Some(GgufValue::U32(1)), None), "layer 3 uses"),
            (file(Some(GgufValue::Bool(true)), None), "layer 3 uses"),
            (file(Some(flags(&[true; 8])), None), "layer 3 uses"),
            (file(Some(flags(&[false; 8])), Some(0)), "layer 0 skips"),
            (
                file(Some(flags(&default[..4])), None),
                "4 entries for 8 layers",
            ),
        ] {
            let got = load_checks(&f, "llama4", 8);
            assert!(
                got.as_deref().is_some_and(|r| r.contains(want)),
                "{got:?} should name {want:?}"
            );
        }
    }
}
