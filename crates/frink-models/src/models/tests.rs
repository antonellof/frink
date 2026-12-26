//! The registry guards from `docs/plans/arch-registry-migration.md`.

use super::facts::tests::{assert_same, behaviour_table_names};
use super::{ArchFacts, REGISTRY};

fn registry_names() -> impl Iterator<Item = &'static str> {
    REGISTRY.iter().flat_map(|def| def.names.iter().copied())
}

/// A name in two definitions would answer from whichever came first; a
/// name the catalog does not know would never be read.
#[test]
fn every_registry_name_resolves_exactly_once() {
    for name in registry_names() {
        let defs = REGISTRY.iter().filter(|d| d.names.contains(&name)).count();
        assert_eq!(defs, 1, "`{name}` is named by {defs} registry entries");
        assert!(
            crate::capability::resolve_profile(name).is_some(),
            "`{name}` is in the registry but not in the catalog"
        );
    }
}

/// `AUDITED_GENERIC_GQA` is derived from the registry (step 10): every
/// name of every definition with evidence, in registry order, once, and
/// nothing else. A catalog name with no definition is never audited, so
/// the only way to audit an architecture is to state it in
/// `crate::models` with its evidence.
#[test]
fn the_audited_list_is_the_registry_with_evidence() {
    let want: Vec<&str> = REGISTRY
        .iter()
        .filter(|d| d.evidence.is_some())
        .flat_map(|d| d.names.iter().copied())
        .collect();
    assert_eq!(crate::capability::AUDITED_GENERIC_GQA, want.as_slice());
    let mut unique = want.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), want.len(), "a name audited twice");
    for def in REGISTRY {
        for name in def.names {
            assert_eq!(
                ArchFacts::of(name).audited,
                def.evidence.is_some(),
                "`{name}`: evidence {:?}",
                def.evidence
            );
        }
    }
    for p in crate::capability::architecture_catalog() {
        if super::find(p.gguf_name).is_none() {
            assert!(
                !crate::capability::is_audited_generic(p.gguf_name),
                "`{}` is audited with no registry definition",
                p.gguf_name
            );
        }
    }
}

/// A definition states every row for its names, so no behaviour table
/// may still carry one: the legacy tables answer [`ArchFacts::DEFAULT`]
/// for every registry name. The catalog and `AUDITED_GENERIC_GQA` are
/// exempt until steps 10 and 11 move them, and so is what they decide
/// (the profile, the audited flag, the family's embedding scale).
#[test]
fn no_registry_name_remains_in_a_legacy_table() {
    let tabled = behaviour_table_names();
    for name in registry_names() {
        assert!(
            !tabled.contains(&name),
            "`{name}` is in the registry and still has a legacy table row"
        );
        let legacy = ArchFacts::from_tables(name);
        let mut want = ArchFacts::DEFAULT;
        want.profile = legacy.profile;
        want.audited = legacy.audited;
        want.scaling.embeddings_scaled_by_sqrt_n_embd =
            legacy.scaling.embeddings_scaled_by_sqrt_n_embd;
        assert_same(name, legacy, want);
    }
}

/// The catalog is built from the definitions (`arch::catalog`), so the
/// two cannot disagree: every name of every definition resolves to that
/// definition's [`super::ModelDef::profile`] under its own spelling, and
/// [`ArchFacts::of`] hands out that row. The build itself refuses a
/// profile named for another name and a name with two rows.
#[test]
fn every_registry_name_resolves_to_its_definitions_profile() {
    for def in REGISTRY {
        assert_eq!(def.profile.gguf_name, def.names[0]);
        for &name in def.names {
            let want = crate::arch::ArchProfile {
                gguf_name: name,
                ..def.profile
            };
            assert_eq!(
                crate::capability::resolve_profile(name),
                Some(&want),
                "`{name}`'s catalog row is not its definition's profile"
            );
            assert_eq!(ArchFacts::of(name).profile, Some(&want), "{name}");
        }
    }
}

/// The catalog fills these in [`ArchFacts::of`]; a definition stating
/// them would be overwritten without a word.
#[test]
fn a_definition_leaves_the_catalog_fields_to_the_catalog() {
    for def in REGISTRY {
        assert!(def.facts.profile.is_none(), "{:?}", def.names);
        assert!(!def.facts.audited, "{:?}", def.names);
        assert!(def.source.starts_with("src/models/"), "{:?}", def.names);
    }
}

/// Two moved rows no fixture in `tests/snapshots/model_config/` reaches
/// (there is no `qwen2` or `qwen2moe` fixture, and
/// `tests/qwen2moe_paris.rs` needs a real checkpoint), so they are pinned
/// here against the llama.cpp lines their files cite.
#[test]
fn the_qwen_rows_no_fixture_reaches_are_pinned() {
    use crate::proj_bias::{output_presence, Presence};
    // qwen2.cpp:27: `output_b`, TENSOR_NOT_REQUIRED.
    assert_eq!(output_presence("qwen2"), Some(Presence::Optional));
    // qwen2moe.cpp:139: `norm_w = false`.
    assert!(ArchFacts::of("qwen2moe").moe.no_topk_renormalize);
    // qwen3moe.cpp:144: `norm_w = true`.
    assert!(!ArchFacts::of("qwen3moe").moe.no_topk_renormalize);
}

/// How each registry graph reads `attention.sliding_window_pattern`,
/// measured as `swa_layers`' two tables are (`load_swa_pattern` callers
/// read an array then a scalar, the `get_arr` readers an array only).
/// No snapshot fixture declares the key on most of these, so the census
/// is pinned here: a definition that drops its row reads the key as dead
/// metadata and serves the seed instead of the file's layout.
#[test]
fn the_registry_pattern_readers_are_pinned() {
    use crate::swa_layers::PatternKeyRead;
    let callers = [
        "cohere2",      // cohere2.cpp:5
        "cohere2moe",   // cohere2moe.cpp:28
        "exaone4",      // exaone4.cpp:7
        "gemma2",       // gemma2.cpp:6
        "gemma3",       // gemma3.cpp:7
        "mellum",       // mellum.cpp:16
        "plamo3",       // plamo3.cpp:9
        "gpt-oss",      // openai-moe.cpp:9
        "llama4",       // llama4.cpp:19
        "olmo2",        // olmo2.cpp:9
        "afmoe",        // afmoe.cpp:17
        "exaone-moe",   // exaone-moe.cpp:6
        "laguna",       // laguna.cpp:42
        "smallthinker", // smallthinker.cpp:9
        "muse-glimmer", // muse-glimmer.cpp:13
        "ricursive",    // ricursive.cpp:24-33, the array then load_swa_pattern(ml, 5)
        "ergo",         // ergo.cpp:22
        "limite",       // limite.cpp:15
    ];
    for name in registry_names() {
        let want = if callers.contains(&name) {
            PatternKeyRead::ArrayThenScalar
        } else if [
            "aion",
            "bienenelfe1",
            "kolibri1",
            "maple",
            "spark2_5",
            "granite_swa",
            "step35",
            "mimo2",
            "lfm3",
            "flint",
            "beam",
            "maion-coder",
            "muse-spark",
            "domynedge",
        ]
        .contains(&name)
        {
            // `get_arr` with no scalar attempt: aion.cpp:12, bienenelfe1.cpp:17,
            // maple.cpp:10, spark2-5.cpp:8, granite-swa.cpp:17,
            // step35.cpp:26, mimo2.cpp:12, lfm3.cpp:13, flint.cpp:13,
            // beam.cpp:23,27, maion-coder.cpp:15,19, muse-spark.cpp:17,
            // domyn-edge.cpp:15.
            PatternKeyRead::PerLayerBool
        } else {
            PatternKeyRead::Unread
        };
        assert_eq!(crate::swa_layers::pattern_key_read(name), want, "{name}");
    }
}

/// The four graphs that norm Q and K AFTER RoPE (`maincoder.cpp:78-95`,
/// `hunyuan-moe.cpp:93-118`, `hunyuan-vl.cpp:56-81` for `hunyuan-dense`,
/// `talkie.cpp:82-91`). No GGUF key states the order, so a definition
/// that drops its row serves the generic "before" order and shifts every
/// layer's attention scores without a shape change.
#[test]
fn the_registry_qk_norm_after_rope_rows_are_pinned() {
    let after = ["hunyuan-dense", "hunyuan-moe", "maincoder", "talkie"];
    for name in registry_names() {
        assert_eq!(
            ArchFacts::of(name).tensors.qk_norm_after_rope,
            after.contains(&name),
            "{name}"
        );
    }
}

/// `hunyuan-dense` inherits `hunyuan-vl`'s NTK-alpha RoPE rescale
/// (`models.h:1830-1834`, `hunyuan-vl.cpp:8-12`); no other registry
/// graph applies it.
#[test]
fn only_hunyuan_dense_rescales_the_rope_base_in_the_registry() {
    for name in registry_names() {
        assert_eq!(
            ArchFacts::of(name).scaling.rope_ntk_alpha,
            name == "hunyuan-dense",
            "{name}"
        );
    }
}

/// `talkie` is the one graph with the embedding skip stream, the
/// per-head scalar Q gain among the registry rows, one of the two with
/// the weightless RMSNorm at every site
/// (`talkie.cpp:26,50-52,68,90,110,123-126,137`; `hrm_text` and
/// `limite` are the others), and its REQUIRED `logit_scale` is multiplied onto the logits
/// (`:5,141`).
#[test]
fn the_talkie_rows_are_pinned() {
    use crate::norm::NormFunction;
    use crate::scalar_multipliers::MultiplierSupport;
    for name in registry_names() {
        let facts = ArchFacts::of(name);
        let is_talkie = name == "talkie";
        assert_eq!(facts.topology.skip_stream, is_talkie, "{name}");
        assert_eq!(facts.tensors.per_head_scalar_qk_gain, is_talkie, "{name}");
        // `hrm_text` shares the weightless norms (#403 step 9h), and so
        // does `limite` (`limite.cpp:108,130,159,229,248`).
        assert_eq!(
            facts.tensors.norm_sites.function == NormFunction::RmsNoParams,
            is_talkie || name == "hrm_text" || name == "limite",
            "{name}"
        );
    }
    // `cohere2` carries the same row (`cohere2.cpp:14,153-154`), so this
    // one is pinned for `talkie` alone.
    assert_eq!(
        ArchFacts::of("talkie").scaling.multipliers,
        MultiplierSupport::TALKIE
    );
}

/// The two graphs whose routed layers sum a dense FFN (`grok`,
/// `arctic`) and the two whose router reads something other than
/// `ffn_norm(ffn_inp)` (`smallthinker`, `arctic`). Both tables emptied
/// into the registry in #403 step 9e, so their membership is pinned
/// here.
#[test]
fn the_registry_parallel_dense_and_router_input_rows_are_pinned() {
    use crate::parallel_dense_ffn::{ARCTIC, GROK};
    use crate::router_input::RouterInput;
    for name in registry_names() {
        let facts = ArchFacts::of(name);
        let want_parallel = match name {
            "grok" => Some(&GROK),
            "arctic" => Some(&ARCTIC),
            _ => None,
        };
        assert_eq!(facts.tensors.parallel_dense, want_parallel, "{name}");
        let want_router = match name {
            "smallthinker" => RouterInput::RawLayerInput,
            "arctic" => RouterInput::NormedLayerInput,
            _ => RouterInput::NormedFfnInput,
        };
        assert_eq!(facts.moe.router_input, want_router, "{name}");
    }
}

/// The two MoE flags whose legacy tables emptied into the registry in
/// #403 step 9e: `bailingmoe` (`bailingmoe.cpp:5,39-54`) and `bienenelfe1`
/// (`bienenelfe1.cpp:52-61`, also as `kolibri1`) ignore `leading_dense_block_count`, as
/// `maion-coder` and `muse-spark` do (their loaders never read it), and `ernie4_5-moe`
/// requires `interleave_moe_layer_step` (`ernie4-5.cpp:11`).
#[test]
fn the_registry_leading_dense_inert_and_interleave_required_rows_are_pinned() {
    for name in registry_names() {
        let facts = ArchFacts::of(name);
        assert_eq!(
            facts.moe.leading_dense_key_is_inert,
            matches!(
                name,
                "bailingmoe" | "bienenelfe1" | "kolibri1" | "maion-coder" | "muse-spark"
            ),
            "{name}"
        );
        assert_eq!(
            facts.moe.interleave_step_required,
            name == "ernie4_5-moe",
            "{name}"
        );
    }
}

/// The remaining step 9e facts (`bailingmoe`, `bailingmoe2`, `deepseek`,
/// `ernie4_5`, `seed_oss`) pinned against the llama.cpp lines their
/// files cite.
#[test]
fn the_step_9e_rows_are_pinned() {
    use crate::norm_sites::StoredNorm;
    use crate::qkv_fused::QkvTensors;

    let bm = ArchFacts::of("bailingmoe");
    assert!(bm.moe.reads_expert_weights_scale);
    assert!(bm.moe.reads_expert_weights_norm);
    assert!(!bm.moe.no_topk_renormalize);

    let bm2 = ArchFacts::of("bailingmoe2");
    assert!(bm2.moe.reads_expert_weights_scale);
    assert!(bm2.moe.reads_expert_weights_norm);
    assert!(bm2.topology.reads_nextn);
    assert_eq!(bm2.tensors.qkv_tensors, QkvTensors::Fused(None));

    let ds = ArchFacts::of("deepseek");
    assert!(ds.moe.reads_expert_weights_scale);
    assert!(!ds.moe.reads_expert_weights_norm);
    assert!(ds.moe.no_topk_renormalize);

    // Created optional at `ernie4-5.cpp:45` and passed as `NULL` to
    // `build_attn` by both graphs: loaded, never added (#650).
    for name in ["ernie4_5", "ernie4_5-moe"] {
        assert_eq!(ArchFacts::of(name).tensors.attn_out_bias, None, "{name}");
        assert_eq!(
            crate::unread_tensors::unread_layer_tensors(name),
            ["attn_output.bias"],
            "{name}"
        );
    }

    let seed = ArchFacts::of("seed_oss");
    assert_eq!(
        seed.tensors.norm_sites.ffn,
        Some(StoredNorm::required(&["post_attention_norm"]))
    );
    assert_eq!(seed.tensors.norm_sites.post_attn, None);
    assert!(!seed.tensors.gpt_oss_layers);
}

/// The upstream throws #650 found unenforced on `bailingmoe`,
/// `bailingmoe2` and `deepseek`, one test per key below.
mod moe_load_throws {
    use super::ArchFacts;
    use crate::test_source::StubSource;
    use frink_gguf::GgufValue;

    const ROWS: [&str; 3] = ["bailingmoe", "bailingmoe2", "deepseek"];
    const LAYERS: usize = 3;

    type Set<'a> = &'a [(&'a str, Option<GgufValue>)];

    /// A file each row's `load_arch_hparams` and `load_arch_tensors`
    /// accept, with `set` replacing keys (`None` drops one).
    fn file(arch: &str, set: Set) -> StubSource {
        let mut keys = vec![
            ("expert_count", Some(GgufValue::U32(4))),
            ("expert_used_count", Some(GgufValue::U32(2))),
            ("expert_shared_count", Some(GgufValue::U32(1))),
            ("expert_gating_func", Some(GgufValue::U32(2))),
            ("leading_dense_block_count", Some(GgufValue::U32(1))),
        ];
        for (k, v) in set {
            let slot = keys
                .iter_mut()
                .find(|(have, _)| have == k)
                .expect("a known key");
            slot.1 = v.clone();
        }
        keys.into_iter()
            .fold(StubSource::with_tensors(&[]), |src, (k, v)| match v {
                Some(v) => src.with_key(&format!("{arch}.{k}"), v),
                None => src,
            })
    }

    fn refusal(arch: &str, set: Set) -> Option<String> {
        ArchFacts::of(arch)
            .rules
            .refusal(&file(arch, set), arch, LAYERS)
    }

    fn assert_refused(arch: &str, set: Set, want: &[&str]) {
        let got = refusal(arch, set);
        for w in want {
            assert!(
                got.as_deref().is_some_and(|r| r.contains(w)),
                "{arch} {set:?}: {got:?} should name {w:?}"
            );
        }
    }

    #[test]
    fn a_complete_file_loads_on_each_row() {
        for arch in ROWS {
            assert_eq!(refusal(arch, &[]), None, "{arch}");
        }
    }

    /// `bailingmoe.cpp:7`, `bailingmoe2.cpp:8`, `deepseek.cpp:7`.
    #[test]
    fn an_absent_expert_shared_count_is_refused_by_name() {
        for (arch, line) in [
            ("bailingmoe", "bailingmoe.cpp:7"),
            ("bailingmoe2", "bailingmoe2.cpp:8"),
            ("deepseek", "deepseek.cpp:7"),
        ] {
            assert_refused(
                arch,
                &[("expert_shared_count", None)],
                &[&format!("`{arch}.expert_shared_count` is absent"), line],
            );
        }
    }

    /// `bailingmoe2.cpp:11` only: `bailingmoe` and `deepseek` hardcode
    /// SOFTMAX (`bailingmoe.cpp:137`, `deepseek.cpp:154`) and never read
    /// the key.
    #[test]
    fn an_absent_expert_gating_func_is_refused_on_bailingmoe2_alone() {
        assert_refused(
            "bailingmoe2",
            &[("expert_gating_func", None)],
            &[
                "`bailingmoe2.expert_gating_func` is absent",
                "bailingmoe2.cpp:11",
            ],
        );
        for arch in ["bailingmoe", "deepseek"] {
            assert_eq!(
                refusal(arch, &[("expert_gating_func", None)]),
                None,
                "{arch}"
            );
        }
    }

    /// `bailingmoe.cpp:41-43`, `bailingmoe2.cpp:32`, `deepseek.cpp:50-52`;
    /// an absent key is the zero the common loader fills in.
    #[test]
    fn a_zero_or_absent_expert_count_is_refused_by_name() {
        for arch in ROWS {
            for v in [Some(GgufValue::U32(0)), None] {
                assert_refused(
                    arch,
                    &[("expert_count", v)],
                    &["expert_count` is 0", &format!("{arch}.cpp:")],
                );
            }
        }
    }

    /// `bailingmoe.cpp:44-46`, `bailingmoe2.cpp:33`, `deepseek.cpp:53-55`
    /// (and `llama-model.cpp:1446` before them), the per-layer array read
    /// at layer 0 as `hparams.n_expert_used()` reads it.
    #[test]
    fn a_zero_or_absent_expert_used_count_is_refused_by_name() {
        let zeros = GgufValue::Array(vec![GgufValue::U32(0); LAYERS]);
        for arch in ROWS {
            for v in [Some(GgufValue::U32(0)), Some(zeros.clone()), None] {
                assert_refused(
                    arch,
                    &[("expert_used_count", v)],
                    &["expert_used_count` is 0", "llama-model.cpp:1446"],
                );
            }
        }
    }

    /// `deepseek.cpp:43`: the throw sits in the MoE branch, so a file
    /// whose every layer is dense loads upstream with no experts, and
    /// loads here; the Ling rows have no dense-only escape.
    #[test]
    fn an_all_dense_deepseek_is_not_refused_for_its_zero_experts() {
        let dense = [
            ("expert_count", None),
            ("expert_used_count", None),
            (
                "leading_dense_block_count",
                Some(GgufValue::U32(LAYERS as u32)),
            ),
        ];
        assert_eq!(refusal("deepseek", &dense), None);
        assert!(refusal("bailingmoe", &dense).is_some());
        assert!(refusal("bailingmoe2", &dense).is_some());
    }
}

/// Every biased-LayerNorm, ungated-GELU, and xIELU table emptied into
/// the registry in #403 step 9f, so their membership across the whole
/// registry is pinned here.
#[test]
fn the_registry_step_9f_tables_are_pinned() {
    use crate::norm::NormFunction;

    let biased_ln = [
        "bloom",
        "codeshell",
        "falcon",
        "gpt2",
        "gptneox",
        "jais",
        "jais2",
        "nemotron",
        "orion",
        "phi2",
        "stablelm",
        "starcoder",
        "starcoder2",
    ];
    let gelu_ungated = [
        "bloom",
        "codeshell",
        "falcon",
        "gpt2",
        "gptneox",
        "mpt",
        "phi2",
        "starcoder",
        "starcoder2",
    ];
    // `nemotron_h` and `nemotron_h_moe` joined in step 9j.
    // `ergo` (`ergo.cpp:140-169`) at the `752103e9` pin.
    let relu_sqr = [
        "arcee",
        "jais2",
        "nemotron",
        "nemotron_h",
        "nemotron_h_moe",
        "ergo",
    ];

    for name in registry_names() {
        let facts = ArchFacts::of(name);
        assert_eq!(
            facts.tensors.norm_sites.function == NormFunction::LayerNormBias,
            biased_ln.contains(&name),
            "{name}: LayerNormBias"
        );
        assert_eq!(
            facts.ffn.gelu_ungated,
            gelu_ungated.contains(&name),
            "{name}: gelu_ungated"
        );
        assert_eq!(
            facts.ffn.relu_sqr,
            relu_sqr.contains(&name),
            "{name}: relu_sqr"
        );
        assert_eq!(facts.ffn.xielu, name == "apertus", "{name}: xielu");
    }
}

/// The projection biases, unread-tensor slots, RoPE factor rules, and
/// LM-head rules moved in #403 step 9f (`apertus`, `arcee`,
/// `codeshell`, `jais2`, `nemotron`, `orion`, `pangu-embedded`,
/// `starcoder2`, plus `ernie4_5` / `ernie4_5-moe`'s unread slots).
#[test]
fn the_step_9f_bias_and_unread_rows_are_pinned() {
    use crate::proj_bias::Presence;
    use crate::required_tensors::OutputHead;
    use crate::rope_factors::{FactorTensors, RopeFactors};

    let apertus = ArchFacts::of("apertus");
    assert_eq!(apertus.tensors.attn_out_bias, Some(Presence::Optional));
    assert_eq!(
        apertus.tensors.unread_layer_tensors,
        &["attn_q_norm.bias", "attn_k_norm.bias"]
    );
    assert_eq!(
        apertus.tensors.output_head,
        OutputHead::Required("apertus.cpp:24")
    );
    assert_eq!(
        apertus.scaling.rope_factors,
        RopeFactors::Applied(FactorTensors::ByScalingType, "apertus.cpp:30-36,87,99,102")
    );

    let arcee = ArchFacts::of("arcee");
    assert_eq!(arcee.tensors.attn_out_bias, None);
    assert_eq!(
        arcee.scaling.rope_factors,
        RopeFactors::Applied(FactorTensors::Freqs, "arcee.cpp:37,80,87,93")
    );

    let orion = ArchFacts::of("orion");
    assert_eq!(orion.tensors.attn_out_bias, None);
    assert_eq!(orion.tensors.ffn_bias, None);
    assert_eq!(
        orion.tensors.output_head,
        OutputHead::Required("orion.cpp:19")
    );

    let nemotron = ArchFacts::of("nemotron");
    assert_eq!(nemotron.tensors.attn_out_bias, Some(Presence::Optional));
    assert_eq!(nemotron.tensors.ffn_bias, Some((Presence::Optional, false)));
    assert_eq!(
        nemotron.tensors.output_head,
        OutputHead::Required("nemotron.cpp:20")
    );

    for arch in ["codeshell", "jais2", "starcoder2"] {
        let f = ArchFacts::of(arch);
        assert_eq!(f.tensors.attn_out_bias, Some(Presence::Required), "{arch}");
        assert_eq!(
            f.tensors.ffn_bias,
            Some((Presence::Required, false)),
            "{arch}"
        );
    }
    assert_eq!(
        ArchFacts::of("codeshell").tensors.output_head,
        OutputHead::ReverseTied {
            head: "codeshell.cpp:25",
            embedding: "codeshell.cpp:15-20",
        }
    );

    let pangu = ArchFacts::of("pangu-embedded");
    assert_eq!(pangu.tensors.attn_out_bias, Some(Presence::Required));
    assert_eq!(pangu.tensors.ffn_bias, None);
    assert_eq!(
        pangu.scaling.rope_factors,
        RopeFactors::Unread(
            FactorTensors::ByScalingType,
            "pangu-embed.cpp:41-46 create, :91-100 pass nullptr"
        )
    );

    for arch in ["ernie4_5", "ernie4_5-moe"] {
        assert_eq!(
            ArchFacts::of(arch).tensors.unread_layer_tensors,
            &["attn_output.bias"],
            "{arch}"
        );
    }
}

/// The rows moved in #403 step 9g (`xverse`, `exaone`, `chatglm`,
/// `openelm`, `deci`, `minicpm`, `smollm3`). `xverse` has no fixture in
/// `tests/snapshots/model_config/`, and `smollm3`'s rule is code, so
/// both are pinned against the lines their files cite.
#[test]
fn the_step_9g_rows_are_pinned() {
    use crate::proj_bias::Presence;
    use crate::qkv_fused::QkvTensors;
    use crate::required_tensors::OutputHead;
    use crate::rope_factors::{FactorTensors, RopeFactors};
    use crate::scalar_multipliers::MultiplierSupport;

    // xverse.cpp:20, flag `0`.
    assert_eq!(
        ArchFacts::of("xverse").tensors.output_head,
        OutputHead::Required("xverse.cpp:20")
    );
    assert_eq!(
        ArchFacts::of("exaone").scaling.rope_factors,
        RopeFactors::Applied(FactorTensors::Freqs, "exaone.cpp:35,75,81,84")
    );

    // Every chatglm fact is the generic path's.
    let chatglm = ArchFacts::of("chatglm");
    let mut want = ArchFacts::DEFAULT;
    want.profile = chatglm.profile;
    want.audited = chatglm.audited;
    super::facts::tests::assert_same("chatglm", chatglm, want);

    let openelm = ArchFacts::of("openelm");
    assert_eq!(openelm.tensors.qkv_tensors, QkvTensors::Fused(None));
    assert_eq!(
        openelm.tensors.output_head,
        OutputHead::TiedOnly("openelm.cpp:23")
    );
    assert_eq!(
        openelm.topology.per_layer_shapes,
        Some(crate::layer_shapes::OPENELM_SHAPES)
    );

    for arch in ["deci", "minicpm"] {
        let f = ArchFacts::of(arch);
        assert_eq!(f.tensors.attn_out_bias, Some(Presence::Optional), "{arch}");
        assert_eq!(
            f.tensors.ffn_bias,
            Some((Presence::Optional, true)),
            "{arch}"
        );
        assert!(
            matches!(
                f.scaling.rope_factors,
                RopeFactors::Applied(FactorTensors::ByScalingType, _)
            ),
            "{arch}"
        );
    }
    assert_eq!(
        ArchFacts::of("deci").topology.per_layer_shapes,
        Some(crate::layer_shapes::DECI_SHAPES)
    );
    assert_eq!(
        ArchFacts::of("minicpm").scaling.multipliers,
        MultiplierSupport::MINICPM
    );

    // smollm3.cpp:5-7: `(il + 1) % 4 != 0` at any depth, window or not.
    for n_layers in [1, 4, 36] {
        for window in [false, true] {
            let rope = crate::rope_layers::rope_layers("smollm3", n_layers, window, 0);
            for il in 0..n_layers {
                assert_eq!(
                    rope.rotates(il, false),
                    (il + 1) % 4 != 0,
                    "smollm3: layer {il} of {n_layers}"
                );
            }
        }
    }
}

/// The rows moved in #403 step 9h (`bitnet`, `gemma`, `glm4`,
/// `glm4moe`, `hrm_text`, `internlm2`, `mistral3`, `nanbeige`, `phi3`),
/// and the tables that emptied with them (`SUB_NORM_ARCHS`,
/// `NO_OUTPUT_NORM`, `NON_PARAMETRIC_RMS_NORM`, `ATTN_GATE_ARCHS` and
/// `phi3`'s arm of `swa_window_override_from_table`). `phi3` has no
/// snapshot fixture, so its two rows are pinned here.
#[test]
fn the_step_9h_rows_are_pinned() {
    use crate::capability::SwaWindowOverride;
    use crate::norm::NormFunction;
    use crate::proj_bias::Presence;
    use crate::qkv_fused::QkvTensors;
    use crate::required_tensors::OutputHead;
    use crate::rope_factors::{FactorTensors, RopeFactors};
    use crate::scalar_multipliers::MultiplierSupport;

    let bitnet = ArchFacts::of("bitnet");
    assert!(bitnet.norm.block_sub_norms);
    assert_eq!(bitnet.tensors.qkv_tensors, QkvTensors::SplitUnbiased);
    assert_eq!(
        bitnet.tensors.output_head,
        OutputHead::TiedOnly("bitnet.cpp:15,164")
    );

    for (arch, line) in [
        ("gemma", Some("gemma.cpp:79")),
        ("gemma2", Some("gemma2.cpp:99")),
        ("gemma3", Some("gemma3.cpp:133")),
        ("phi2", Some("phi2.cpp:86")),
        ("phi3", Some("phi3.cpp:112")),
        // `phimoe.cpp` builds `phi3`'s graph.
        ("phimoe", Some("phi3.cpp:112")),
        // `kq_scale`, as every other row.
        ("jais", None),
        ("granite", None),
        ("grok", None),
        ("limite", None),
    ] {
        assert_eq!(ArchFacts::of(arch).scaling.scales_query, line, "{arch}");
    }

    let gemma = ArchFacts::of("gemma");
    assert!(gemma.scaling.embeddings_scaled_by_sqrt_n_embd);
    assert_eq!(
        gemma.tensors.output_head,
        OutputHead::TiedOnly("gemma.cpp:20")
    );
    assert_eq!(
        ArchFacts::of("internlm2").tensors.output_head,
        OutputHead::Required("internlm2.cpp:20")
    );

    assert!(ArchFacts::of("glm4").topology.reads_nextn);
    let glm4moe = ArchFacts::of("glm4moe");
    assert!(glm4moe.topology.reads_nextn);
    assert!(glm4moe.moe.sigmoid_by_default);
    assert!(glm4moe.moe.reads_expert_weights_norm);
    assert!(glm4moe.moe.reads_expert_weights_scale);
    assert_eq!(
        glm4moe.tensors.norm_sites.ffn,
        Some(crate::norm_sites::StoredNorm::required(&[
            "post_attention_norm"
        ]))
    );
    assert_eq!(glm4moe.tensors.norm_sites.post_attn, None);

    let hrm = ArchFacts::of("hrm_text");
    assert_eq!(hrm.tensors.norm_sites.function, NormFunction::RmsNoParams);
    assert_eq!(hrm.tensors.norm_sites.output, None);
    assert_eq!(hrm.tensors.attn_gate, Some(crate::attn_gate::HRM_TEXT));
    assert_eq!(hrm.scaling.multipliers, MultiplierSupport::EMBEDDING_ONLY);

    let mistral3 = ArchFacts::of("mistral3");
    assert_eq!(mistral3.tensors.attn_out_bias, Some(Presence::Optional));
    assert_eq!(mistral3.tensors.ffn_bias, Some((Presence::Optional, true)));
    assert!(matches!(
        mistral3.scaling.rope_factors,
        RopeFactors::Applied(FactorTensors::ByScalingType, _)
    ));

    let nanbeige = ArchFacts::of("nanbeige");
    assert_eq!(
        nanbeige.topology.per_layer_shapes,
        Some(crate::layer_shapes::NANBEIGE_SHAPES)
    );
    assert!(matches!(
        nanbeige.scaling.rope_factors,
        RopeFactors::Applied(FactorTensors::Freqs, _)
    ));

    // phi3.cpp:13-23 drops a declared window at every depth; `phi4`, the
    // frink-only alias with its own unaudited row, honours it as before.
    for n_layers in [1, 32, 40, 64] {
        assert_eq!(
            crate::capability::swa_window_override("phi3", n_layers),
            SwaWindowOverride::Drop
        );
        assert_eq!(
            crate::capability::swa_window_override("phi4", n_layers),
            SwaWindowOverride::Honour
        );
    }
    assert!(matches!(
        ArchFacts::of("phi3").scaling.rope_factors,
        RopeFactors::Applied(FactorTensors::LongRopePair, _)
    ));
}

/// The rows moved in #403 step 9i (`mamba`, `mamba2`, `jamba`,
/// `falcon-h1`, `granitehybrid`, `granite-hybrid`), and the tables that
/// emptied with them (`PURE_RECURRENT`, `PARALLEL_WITH_ATTENTION`,
/// `UNREAD_LAYER_TENSORS`, `ROPE_GATED_ON_FINETUNED`, and the rows of
/// `NO_TOPK_RENORMALIZE_ARCHITECTURES`). Each is the one row of its kind
/// in the registry, so membership is pinned across every registry name.
#[test]
fn the_step_9i_rows_are_pinned() {
    use crate::layer_shapes::ZeroKvLayer;
    use crate::rope_layers::RopeLayers;

    for name in registry_names() {
        let facts = ArchFacts::of(name);
        let want = match name {
            "mamba" => Some(ZeroKvLayer::Mamba1),
            "mamba2" => Some(ZeroKvLayer::Mamba2),
            _ => None,
        };
        assert_eq!(facts.topology.pure_recurrent_block, want, "{name}");
        assert_eq!(facts.topology.parallel_ssm, name == "falcon-h1", "{name}");
        assert_eq!(
            facts.topology.rope_gated_on_finetuned,
            [
                "granite",
                "granitehybrid",
                "granite-hybrid",
                "graniteswitch"
            ]
            .contains(&name),
            "{name}"
        );
    }
    // jamba.cpp:170 passes `norm_w = false`.
    assert!(ArchFacts::of("jamba").moe.no_topk_renormalize);
    assert_eq!(
        ArchFacts::of("falcon-h1").tensors.unread_layer_tensors,
        &["attn_output.bias"]
    );
    // No attention to rotate on `mamba` / `mamba2`, and `jamba.cpp`
    // builds no RoPE on its attention layers, at any depth.
    for arch in ["jamba", "mamba", "mamba2"] {
        for n_layers in [1, 4, 32] {
            assert_eq!(
                crate::rope_layers::rope_layers(arch, n_layers, false, 0),
                RopeLayers::Never,
                "{arch}"
            );
        }
    }
    // The alias differs from `granitehybrid` in its reach note alone.
    let mut alias = ArchFacts::of("granite-hybrid");
    let base = ArchFacts::of("granitehybrid");
    assert_eq!(
        alias.topology.per_layer_shapes,
        Some(crate::layer_shapes::GRANITE_HYBRID_ALIAS_SHAPES)
    );
    alias.topology.per_layer_shapes = base.topology.per_layer_shapes;
    alias.profile = base.profile;
    super::facts::tests::assert_same("granite-hybrid", alias, base);
}

/// The rows moved in #403 step 9j (`lfm2`, `lfm2moe`, `minimax-01`,
/// `minimax-m2`, `nemotron_h`, `nemotron_h_moe`, `plamo2`, `qwen35`,
/// `qwen35moe`, `qwen3next`) emptied eleven tables; each table's
/// membership is pinned here across every registry name, so a
/// definition that drops its row, or one that gains it by accident.
/// `qwen4exp` shares `qwen35`'s interleaved `[q|gate]` full-attention
/// seam and its trunk norm sites (`qwen4exp.cpp:268,290`), and its
/// reads-nextn block, so it sits in the `qwen35` group for the rows
/// this test pins; its own seams (hyper-connections, the QSA indexer,
/// the PLE hash) are not among these tables. `clover_moe` is
/// `qwen35moe`'s layers (`clover-moe.cpp`) with no MTP block, so it
/// holds every row of the group but `reads_nextn`.
/// turns this red.
#[test]
fn the_step_9j_rows_are_pinned() {
    use crate::norm_sites::StoredNorm;
    use crate::proj_bias::Presence;
    use crate::qkv_fused::QkvTensors;
    use crate::rope_layers::RopeLayers;
    use crate::scalar_multipliers::MultiplierSupport;
    use frink_moe::GatingFunction;

    let qwen35 = ["qwen35", "qwen35moe", "qwen3next", "qwen4exp", "clover_moe"];
    let lfm = ["lfm2", "lfm2moe", "lfm3"];
    let nemotron_h = ["nemotron_h", "nemotron_h_moe"];
    for name in registry_names() {
        let f = ArchFacts::of(name);
        assert_eq!(
            f.topology.shortconv,
            lfm.contains(&name),
            "{name}: shortconv"
        );
        assert_eq!(
            f.tensors.q_gate_interleaved,
            qwen35.contains(&name),
            "{name}: q_gate_interleaved"
        );
        assert_eq!(
            f.tensors.per_head_distinct_qk_norm,
            matches!(name, "plamo2" | "k2-horizon"),
            "{name}: per_head_distinct_qk_norm"
        );
        let sites = f.tensors.norm_sites;
        assert_eq!(
            sites.output == Some(StoredNorm::required(&["token_embd_norm"])),
            ["lfm2", "lfm2moe"].contains(&name),
            "{name}: output norm under the embedding name"
        );
        assert_eq!(
            sites.ffn == Some(StoredNorm::required(&["attn_norm"])),
            nemotron_h.contains(&name),
            "{name}: one norm per layer"
        );
        let gated = matches!(f.moe.gating_literal, Some(GatingFunction::Sigmoid));
        assert_eq!(
            gated,
            ["llama4", "mimo2", "nemotron_h_moe"].contains(&name),
            "{name}: SIGMOID gating literal"
        );
    }
    for arch in qwen35 {
        let f = ArchFacts::of(arch);
        // `clover-moe.cpp:67` walks the trunk alone.
        assert_eq!(f.topology.reads_nextn, arch != "clover_moe", "{arch}");
        assert_eq!(
            f.tensors.norm_sites.ffn,
            Some(StoredNorm::required(&["post_attention_norm"])),
            "{arch}"
        );
        assert_eq!(f.tensors.norm_sites.post_attn, None, "{arch}");
    }
    for arch in nemotron_h {
        let f = ArchFacts::of(arch);
        assert!(f.ffn.relu_sqr, "{arch}");
        assert_eq!(f.tensors.attn_out_bias, Some(Presence::Optional), "{arch}");
        for n_layers in [1, 4, 52] {
            assert_eq!(
                crate::rope_layers::rope_layers(arch, n_layers, false, 0),
                RopeLayers::Never,
                "{arch}"
            );
        }
    }
    let nemotron_h = ArchFacts::of("nemotron_h");
    let moe = ArchFacts::of("nemotron_h_moe");
    assert_eq!(
        nemotron_h.tensors.ffn_bias,
        Some((Presence::Optional, false))
    );
    assert_eq!(moe.tensors.ffn_bias, None);
    assert!(moe.moe.reads_expert_weights_norm && moe.moe.reads_expert_weights_scale);
    assert!(moe.topology.reads_nextn && !nemotron_h.topology.reads_nextn);
    assert_eq!(
        ArchFacts::of("minimax-01").scaling.multipliers,
        MultiplierSupport::MINIMAX_01
    );
    assert_eq!(
        ArchFacts::of("plamo2").tensors.qkv_tensors,
        QkvTensors::Fused(None)
    );
}
