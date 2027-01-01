//! `ArchFacts` against the tables it is built from, and the loader
//! against the facts.

use super::*;
use crate::loader::arch_tables as t;

/// A name no table has a row for.
pub(crate) const ABSENT: &str = "frink-test-absent-from-every-table";

/// Every name some table keys on, plus the catalog, the registry, an
/// alias and a name nobody knows.
pub(crate) fn every_tabled_name() -> Vec<&'static str> {
    let mut names: Vec<&'static str> = crate::capability::architecture_catalog()
        .iter()
        .map(|p| p.gguf_name)
        .collect();
    names.extend(crate::capability::AUDITED_GENERIC_GQA);
    names.extend(crate::models::REGISTRY.iter().flat_map(|d| d.names));
    names.extend(behaviour_table_names());
    names.extend(["llama-embed", "granite-moe", "gpt-oss", ABSENT]);
    names.sort_unstable();
    names.dedup();
    names
}

/// Every name a BEHAVIOUR table keys on: everything above but the
/// catalog and `AUDITED_GENERIC_GQA`, which plan steps 10 and 11 move.
pub(crate) fn behaviour_table_names() -> Vec<&'static str> {
    let mut names: Vec<&'static str> = Vec::new();
    names.extend(t::SIGMOID_GATING_ARCHITECTURES);
    names.extend(crate::act_layers::CLAMP_BEFORE_SILU.iter().map(|r| r.0));
    names.extend(
        crate::layer_shapes::PER_LAYER_SHAPE_ARCHS
            .iter()
            .map(|r| r.0),
    );
    names.extend(
        crate::swa_layers::PER_LAYER_ARRAY_READERS
            .iter()
            .map(|r| r.0),
    );
    names.extend(
        crate::swa_layers::LOAD_SWA_PATTERN_CALLERS
            .iter()
            .map(|r| r.0),
    );
    names.extend(
        crate::qk_layer_norm::PER_HEAD_LAYER_NORM_QK
            .iter()
            .map(|r| r.0),
    );
    names.extend(crate::mtp_blocks::NEXTN_READERS.iter().map(|r| r.0));
    names.extend(crate::rope_factors::ROPE_FACTOR_GRAPHS.iter().map(|r| r.0));
    names.extend(crate::required_tensors::OUTPUT_HEADS.iter().map(|r| r.0));
    names.sort_unstable();
    names.dedup();
    names
}

/// The rules agree when they answer alike on a grid that reaches every
/// hparam-keyed arm today's functions have (EXAONE-4's 64 layers,
/// Gemma's 46 and 62, Baichuan's 40, a zero head width).
fn assert_rules_agree(name: &str, a: HparamRules, b: HparamRules) {
    let HparamRules {
        swa_window_override: wa,
        attention_scale_override: sa,
        rope_layers: ra,
        load_checks: ca,
        weightless_qk_norm: qa,
        required_keys: ka,
        config_checks: xa,
    } = a;
    let HparamRules {
        swa_window_override: wb,
        attention_scale_override: sb,
        rope_layers: rb,
        load_checks: cb,
        weightless_qk_norm: qb,
        required_keys: kb,
        config_checks: xb,
    } = b;
    assert_eq!(ka, kb, "{name}: required_keys");
    for n_experts in [0, 1, 16, 128] {
        assert_eq!(
            qa(name, n_experts),
            qb(name, n_experts),
            "{name}: weightless_qk_norm({n_experts})"
        );
    }
    // An empty file: every check that reads a key or a tensor answers.
    let empty = crate::test_source::StubSource::with_tensors(&[]);
    let config = crate::config::test_dense_fixture();
    assert_eq!(
        xa(&empty, &config),
        xb(&empty, &config),
        "{name}: config_checks"
    );
    for n_layers in [0, 1, 4] {
        assert_eq!(
            ca(&empty, name, n_layers),
            cb(&empty, name, n_layers),
            "{name}: load_checks({n_layers})"
        );
    }
    for n_layers in [1, 4, 26, 40, 46, 62, 63, 64, 65] {
        assert_eq!(
            wa(name, n_layers),
            wb(name, n_layers),
            "{name}: swa_window_override({n_layers})"
        );
        for head_dim in [0, 128, 256] {
            assert_eq!(
                sa(name, n_layers, 4608, 32, head_dim),
                sb(name, n_layers, 4608, 32, head_dim),
                "{name}: attention_scale_override({n_layers}, head_dim {head_dim})"
            );
        }
        for window in [false, true] {
            for dense in [0, 1, 3] {
                assert_eq!(
                    ra(name, n_layers, window, dense),
                    rb(name, n_layers, window, dense),
                    "{name}: rope_layers({n_layers}, {window}, {dense})"
                );
            }
        }
    }
}

/// Field by field, with no `..`: a field added to [`ArchFacts`] does not
/// compile here until the agreement tests compare it.
pub(crate) fn assert_same(name: &str, got: ArchFacts, want: ArchFacts) {
    let ArchFacts {
        profile,
        audited,
        moe,
        swa,
        ffn,
        norm,
        scaling,
        topology,
        tensors,
        rules,
    } = got;
    assert_eq!(
        profile.map(|p| p.gguf_name),
        want.profile.map(|p| p.gguf_name),
        "{name}: profile"
    );
    assert_eq!(profile, want.profile, "{name}: profile row");
    assert_eq!(audited, want.audited, "{name}: audited");
    assert_eq!(moe, want.moe, "{name}: moe");
    assert_eq!(swa, want.swa, "{name}: swa");
    assert_eq!(ffn, want.ffn, "{name}: ffn");
    assert_eq!(norm, want.norm, "{name}: norm");
    assert_eq!(scaling, want.scaling, "{name}: scaling");
    assert_eq!(topology, want.topology, "{name}: topology");
    assert_eq!(tensors, want.tensors, "{name}: tensors");
    assert_rules_agree(name, rules, want.rules);
}

/// `DEFAULT` is what a name absent from every table gets, so a legacy
/// default that changes (a table's `unwrap_or`, a `match` arm's `_`)
/// cannot leave the constant stating the old one.
#[test]
fn default_is_a_name_absent_from_every_table() {
    assert_same(ABSENT, ArchFacts::from_tables(ABSENT), ArchFacts::DEFAULT);
}

/// For every name any table keys on, the facts the loaders read
/// ([`ArchFacts::of`]) state what each public lookup answers. For a
/// registry name, a row left behind in (or added to) a legacy table the
/// definition does not state turns this red.
#[test]
fn the_facts_agree_with_every_public_lookup() {
    use crate::capability as cap;
    for name in every_tabled_name() {
        let profile = cap::resolve_profile(name);
        // A row no public lookup answers for: the registry entry's, else
        // the table's. `no_registry_name_remains_in_a_legacy_table` holds
        // the table to nothing for a registry name.
        let def = crate::models::find(name).map(|d| d.facts);
        let want = ArchFacts {
            profile,
            audited: cap::is_audited_generic(name),
            moe: MoeFacts {
                sigmoid_by_default: def
                    .map_or(t::SIGMOID_GATING_ARCHITECTURES.contains(&name), |f| {
                        f.moe.sigmoid_by_default
                    }),
                // No legacy table: only a definition states it.
                gating_literal: def.and_then(|f| f.moe.gating_literal),
                // No legacy table: only a definition states it.
                interleave_step_honoured: def.and_then(|f| f.moe.interleave_step_honoured),
                interleave_step_required: crate::moe_interleave::interleave_step_refusal(
                    name, None,
                )
                .is_some(),
                // No legacy table: only a definition states it.
                latent: def.and_then(|f| f.moe.latent),
                latent_norms: def.and_then(|f| f.moe.latent_norms),
                value_experts: def.and_then(|f| f.moe.value_experts),
                per_layer_expert_width: def.and_then(|f| f.moe.per_layer_expert_width),
                expert_norms: def.and_then(|f| f.moe.expert_norms),
                chunk_experts: def.and_then(|f| f.moe.chunk_experts),
                shared_expert_count_literal: def.and_then(|f| f.moe.shared_expert_count_literal),
                dense_by_router_absence: def.and_then(|f| f.moe.dense_by_router_absence),
                selection_bias_tensor: def
                    .map_or("exp_probs_b.bias", |f| f.moe.selection_bias_tensor),
                // No legacy table: only a definition states it.
                reads_expert_weights_norm: def.is_some_and(|f| f.moe.reads_expert_weights_norm),
                reads_expert_weights_scale: def.is_some_and(|f| f.moe.reads_expert_weights_scale),
                // No legacy table: only a definition states it.
                no_topk_renormalize: def.is_some_and(|f| f.moe.no_topk_renormalize),
                // No legacy table: only a definition states it.
                leading_dense_key_is_inert: def.is_some_and(|f| f.moe.leading_dense_key_is_inert),
                routed_weight_before_ffn: crate::routed_weight_site::weight_before_ffn(name),
                router_input: crate::router_input::router_input(name),
                selection: def.map_or(frink_moe::SelectionRule::BiasAfterGating, |f| {
                    f.moe.selection
                }),
            },
            swa: SwaFacts {
                default_layout: cap::default_swa_layout(name),
                window_required: crate::swa_geometry::window_required(name),
                rope_base_required: crate::swa_geometry::swa_rope_base_required(name),
                layers_unscaled_rope: crate::swa_geometry::swa_layers_unscaled_rope(name),
                full_layers_rotate_half: crate::swa_geometry::full_layers_rotate_half(name),
                layers_drop_rope_factors: crate::swa_geometry::swa_layers_drop_rope_factors(name),
                layers_drop_rope_magnitude: def.and_then(|f| f.swa.layers_drop_rope_magnitude),
                rope_base_follows_model: cap::swa_rope_base_follows_model(name),
                rope_scale_follows_model: cap::swa_rope_scale_follows_model(name),
                rope_base_key_unread: def.and_then(|f| f.swa.rope_base_key_unread),
                // No legacy table: only a definition states it.
                chunked: def.and_then(|f| f.swa.chunked),
                pattern_key_read: crate::swa_layers::pattern_key_read(name),
                // No legacy table: only a definition states it.
                second_head_width: def.and_then(|f| f.swa.second_head_width),
            },
            ffn: FfnFacts {
                // No legacy table: only a definition states it.
                length_counts_gate_and_up: def.is_some_and(|f| f.ffn.length_counts_gate_and_up),
                geglu: cap::uses_geglu(name),
                // No legacy table: only a definition states it.
                geglu_erf: def.is_some_and(|f| f.ffn.geglu_erf),
                // Explicit legacy rows outside `crate::models` so
                // `uses_relu_sqr` (which routes through `ArchFacts::of`)
                // is not compared with itself.
                relu_sqr: def.map_or(
                    matches!(name, "plm" | "nemotron_h" | "nemotron_h_moe"),
                    |f| f.ffn.relu_sqr,
                ),
                // No legacy table: every ungated GELU graph is in `crate::models`.
                gelu_ungated: def.is_some_and(|f| f.ffn.gelu_ungated),
                gelu_ungated_by_file: def.is_some_and(|f| f.ffn.gelu_ungated_by_file),
                reglu: cap::uses_reglu(name),
                reglu_sqr: def.is_some_and(|f| f.ffn.reglu_sqr),
                // No legacy table: `apertus` is in `crate::models`.
                xielu: def.is_some_and(|f| f.ffn.xielu),
                reads_swiglu_clamps: crate::act_layers::reads_swiglu_clamps(name),
                // No legacy table: only a definition states it.
                dense_swiglu_clamp: def.and_then(|f| f.ffn.dense_swiglu_clamp),
                clamp_before_silu: crate::act_layers::clamp_form(name)
                    == frink_moe::ClampForm::BeforeSilu,
            },
            norm: NormFacts {
                // No legacy table: only a definition states it.
                norm_by_rms_eps_key: def.is_some_and(|f| f.norm.norm_by_rms_eps_key),
                block_sub_norms: crate::sub_norms::block_sub_norms(name),
                // Through the public step: the literal shows as a model
                // epsilon that is ignored.
                post_norm_eps_literal: (crate::norm::post_norm_eps(name, 0.5) != 0.5)
                    .then(|| crate::norm::post_norm_eps(name, 0.5)),
                // No legacy table: only a definition states them.
                post_norm_eps_key: def.and_then(|f| f.norm.post_norm_eps_key),
                block_norms: def.map_or(crate::post_norm::BlockNorms::SANDWICH, |f| {
                    f.norm.block_norms
                }),
                rms_groups_key: def.and_then(|f| f.norm.rms_groups_key),
            },
            scaling: ScalingFacts {
                multipliers: crate::scalar_multipliers::multiplier_support(name),
                // No legacy table: only a definition states it.
                logit_softcap: def.is_some_and(|f| f.scaling.logit_softcap),
                // No legacy table: only a definition states it.
                no_flash_attn: def.is_some_and(|f| f.scaling.no_flash_attn),
                // No legacy table: only a definition states it.
                scales_query: def.and_then(|f| f.scaling.scales_query),
                // No legacy table: only a definition states it.
                logit_sigmoid_cap: def.and_then(|f| f.scaling.logit_sigmoid_cap),
                // The family's half from the catalog; a definition
                // states its own (`afmoe`, the Gemma rows).
                embeddings_scaled_by_sqrt_n_embd: def.map_or(
                    profile.is_some_and(|p| cap::embeddings_scaled_by_sqrt_n_embd(name, p.family)),
                    |f| f.scaling.embeddings_scaled_by_sqrt_n_embd,
                ),
                // Read: a declared clamp survives; required: an absent
                // one is refused.
                clamp_kqv: matches!(
                    crate::clamp_kqv::resolve_clamp(name, Some(1.0)),
                    Ok(Some(_))
                )
                .then(|| crate::clamp_kqv::resolve_clamp(name, None).is_err()),
                // No legacy table: only a definition states it.
                attn_temperature_literal: def.and_then(|f| f.scaling.attn_temperature_literal),
                // No legacy table: only a definition states it.
                attn_temperature_keyed: def.and_then(|f| f.scaling.attn_temperature_keyed),
                reads_attn_value_scale: crate::attn_value_scale::resolve_attn_value_scale(
                    name,
                    Some(0.5),
                )
                .is_some(),
                // Through the public step: a rescaling architecture moves
                // the base, every other one returns it.
                rope_ntk_alpha: crate::rope_ntk_alpha::ntk_alpha_scaled_rope_base(
                    name,
                    10_000.0,
                    128,
                    Some(50.0),
                ) != 10_000.0,
                // No legacy table: only a definition states it.
                fixed_rope: def.and_then(|f| f.scaling.fixed_rope),
                // The definition's statement, else the legacy row.
                rope_factors: def.map_or(crate::rope_factors::rope_factors_from_table(name), |f| {
                    f.scaling.rope_factors
                }),
            },
            topology: TopologyFacts {
                pure_recurrent_block: crate::layer_shapes::pure_recurrent_block(name),
                rope_pattern_read: crate::rope_layers::rope_pattern_read(name),
                skip_stream: crate::skip_stream::has_skip_stream(name),
                // No legacy table: only a definition states it.
                keeps_every_row: def.and_then(|f| f.topology.keeps_every_row),
                beside_attention: def.map_or(crate::beside_attention::BesideAttention::None, |f| {
                    f.topology.beside_attention
                }),
                // No legacy table: only a definition states it.
                alibi: def.and_then(|f| f.topology.alibi),
                rope_gated_on_finetuned: crate::rope_finetuned::unrotated(name, Some(false)),
                parallel_residual: crate::parallel_residual::parallel_residual(name),
                per_layer_shapes: def.map_or(
                    crate::layer_shapes::PER_LAYER_SHAPE_ARCHS
                        .iter()
                        .find(|r| r.0 == name)
                        .map(|r| r.1),
                    |f| f.topology.per_layer_shapes,
                ),
                reads_nextn: crate::mtp_blocks::reads_nextn(name),
                split_kv_head_dims: crate::kv_head_dims::admits_split_kv_head_dims(name),
                shortconv: crate::shortconv::is_shortconv_architecture(name),
                // No legacy table: only a definition states it.
                residual_form: def.map_or(crate::residual_form::ResidualForm::Sum, |f| {
                    f.topology.residual_form
                }),
                // No legacy table: only a definition states it.
                adapter_switch: def.and_then(|f| f.topology.adapter_switch),
                // No legacy table: only a definition states it.
                mudd: def.and_then(|f| f.topology.mudd),
                // No legacy table: only a definition states it.
                text_position_embedding_rows: def
                    .and_then(|f| f.topology.text_position_embedding_rows),
            },
            tensors: TensorFacts {
                gpt_oss_layers: name == "gpt-oss",
                norm_sites: crate::norm_sites::NormSites::for_arch(name),
                per_head_layer_norm_qk: crate::qk_layer_norm::per_head_layer_norm_lines(name),
                per_head_scalar_qk_gain: cap::uses_per_head_scalar_qk_gain(name),
                per_head_distinct_qk_norm: cap::uses_per_head_distinct_qk_norm(name),
                q_gate_interleaved: crate::attn_gate::q_gate_interleaved(name),
                post_norms_both_or_neither: crate::norm_sites::post_norms_both_or_neither(name),
                shared_expert_sum_scale: crate::parallel_dense_ffn::shared_expert_sum_scale(
                    name, true,
                ),
                weightless_embedding_norm: crate::norm_sites::weightless_embedding_norm(name),
                // No legacy table: only a definition states it.
                qk_norm_after_rope: def.is_some_and(|f| f.tensors.qk_norm_after_rope),
                attn_out_bias: crate::proj_bias::attn_out_presence(name),
                ffn_bias: crate::proj_bias::ffn_presence(name),
                output_bias: crate::proj_bias::output_presence(name),
                // No legacy table: only a definition states it.
                position_embd: def.and_then(|f| f.tensors.position_embd),
                attn_gate: crate::attn_gate::attn_gate_spec(name),
                qkv_tensors: crate::qkv_fused::qkv_tensors(name),
                parallel_dense: crate::parallel_dense_ffn::parallel_dense_ffn(name),
                attn_norm_2_feeds_attention: crate::norm_sites::attn_norm_2_feeds_attention(name),
                conv_output_post_normed: crate::shortconv::conv_output_post_normed(name),
                // Explicit legacy row outside `crate::models` so
                // `unread_layer_tensors` (which routes through
                // `ArchFacts::of`) is not compared with itself.
                unread_layer_tensors: def.map_or(
                    if name == "falcon-h1" {
                        &["attn_output.bias"][..]
                    } else {
                        &[]
                    },
                    |f| f.tensors.unread_layer_tensors,
                ),
                // The definition's statement, else the legacy row.
                output_head: def
                    .map_or(crate::required_tensors::output_head_from_table(name), |f| {
                        f.tensors.output_head
                    }),
                // No legacy table: only a definition states it.
                vocab_size_out: def.and_then(|f| f.tensors.vocab_size_out),
                // No legacy table: only a definition states it.
                value_residual: def.and_then(|f| f.tensors.value_residual),
                // No legacy table: only a definition states them.
                value_embd: def.and_then(|f| f.tensors.value_embd),
                value_anchor: def.and_then(|f| f.tensors.value_anchor),
                xsa: def.and_then(|f| f.tensors.xsa),
            },
            rules: HparamRules {
                swa_window_override: cap::swa_window_override,
                attention_scale_override: cap::attention_scale_override,
                rope_layers: crate::rope_layers::rope_layers,
                load_checks: def.map_or(super::no_load_checks, |f| f.rules.load_checks),
                weightless_qk_norm: crate::weightless_qk_norm::weightless_qk_norm,
                required_keys: def.map_or(&[], |f| f.rules.required_keys),
                config_checks: def.map_or(super::no_config_checks, |f| f.rules.config_checks),
            },
        };
        assert_same(name, ArchFacts::of(name), want);
        assert_eq!(
            cap::uses_relu_sqr(name),
            want.ffn.relu_sqr,
            "{name}: uses_relu_sqr"
        );
        assert_eq!(
            cap::uses_gelu_ungated(name),
            want.ffn.gelu_ungated,
            "{name}: uses_gelu_ungated"
        );
        assert_eq!(
            crate::act_layers::uses_xielu(name),
            want.ffn.xielu,
            "{name}: uses_xielu"
        );
        assert_eq!(
            crate::unread_tensors::unread_layer_tensors(name),
            want.tensors.unread_layer_tensors,
            "{name}: unread_layer_tensors"
        );
    }
}

/// Plan risk 1: the config loader keys on the RAW name. `llama-embed`
/// is the one alias `canonical_architecture` folds, and on the config
/// side it keeps its own catalog row -- a deferred embedding row since
/// #421, because llama.cpp builds no output head for it.
#[test]
fn config_facts_are_keyed_on_the_raw_name() {
    let raw = ArchFacts::of("llama-embed");
    assert_eq!(raw.profile.map(|p| p.gguf_name), Some("llama-embed"));
    assert_eq!(
        crate::capability::canonical_architecture("llama-embed"),
        "llama"
    );
    assert!(
        !raw.audited,
        "llama.cpp computes no logits for llama-embed (#421)"
    );
}

/// A row on a name the catalog does not know can never be read: the
/// loader refuses the name before it reads any facts.
#[test]
fn every_tabled_name_is_a_catalog_name() {
    // `NEXTN_READERS` is a census of llama.cpp's graphs, measured over
    // all of `src/models/`, and names some frink has no row for.
    let census = |n: &str| crate::mtp_blocks::NEXTN_READERS.iter().any(|r| r.0 == n);
    for name in every_tabled_name() {
        if name == ABSENT || census(name) {
            continue;
        }
        assert!(
            crate::capability::resolve_profile(name).is_some(),
            "`{name}` has a table row but no catalog row, so the row is dead"
        );
    }
}

/// The derived key lists answer as they did when they lived in
/// `capability.rs` and read the tables by name.
#[test]
fn the_refused_key_lists_derive_from_the_facts() {
    let gemma = ArchFacts::of("gemma3");
    assert!(gemma.unsupported_feature_keys("gemma3").is_empty());
    let grok = ArchFacts::of("grok");
    let keys: Vec<String> = grok
        .unsupported_feature_keys("grok")
        .into_iter()
        .map(|(k, _)| k)
        .collect();
    assert!(!keys.iter().any(|k| k.contains("softcapping")), "{keys:?}");
    let llama = ArchFacts::of("llama");
    assert!(llama
        .unsupported_feature_keys("llama")
        .iter()
        .any(|(k, _)| k == "llama.attn_logit_softcapping"));
    // The scaling keys are the complement of the multiplier row.
    let granite: Vec<String> = ArchFacts::of("granite")
        .unsupported_scaling_keys("granite")
        .into_iter()
        .map(|(k, _, _)| k)
        .collect();
    assert!(!granite.contains(&"granite.residual_scale".to_string()));
    assert!(llama
        .unsupported_scaling_keys("llama")
        .iter()
        .any(|(k, _, _)| k == "llama.residual_scale"));
}

/// `ModelConfig::from_gguf` reads these through [`ArchFacts`]; a direct
/// call creeping back would bypass whatever a `models/<arch>.rs` later
/// supplies. The source is scanned rather than trusted.
#[test]
fn the_config_loader_reads_the_tables_only_through_the_facts() {
    let src = code_only(include_str!("../loader/model_config.rs"));
    // A table is used as `NAME.contains(..)` / `NAME.iter()`; the bare
    // name also appears inside the best-effort strings the snapshots pin.
    for direct in [
        "arch_tables",
        "from_tables(",
        "rope_finetuned::unrotated(",
        "resolve_profile(",
        "capability::unsupported_feature_keys",
        "capability::unsupported_scaling_keys",
        "pure_recurrent_block(",
        "NORM_BY_RMS_EPS_KEY.",
        "LEADING_DENSE_KEY_IS_INERT.",
        "FFN_LENGTH_COUNTS_GATE_AND_UP.",
        "rope_pattern_read(",
        "GATING_LITERAL_ARCHITECTURES.",
        "SIGMOID_GATING_ARCHITECTURES.",
        "EXPERT_WEIGHTS_NORM_READERS.",
        "NO_TOPK_RENORMALIZE_ARCHITECTURES.",
        "EXPERT_WEIGHTS_SCALE_READERS.",
        "capability::swa_window_override",
        "window_required(",
        "swa_rope_base_required(",
        "swa_layers_unscaled_rope(",
        "default_swa_layout(",
        "multiplier_support(",
        "embeddings_scaled_by_sqrt_n_embd(",
        "capability::attention_scale_override",
        "swa_rope_base_follows_model(",
        "uses_geglu(",
        "uses_relu_sqr(",
        "uses_gelu_ungated(",
        "uses_reglu(",
        "uses_xielu(",
        "reads_swiglu_clamps(",
        "full_layers_rotate_half(",
        "swa_layers_drop_rope_factors(",
        "swa_rope_scale_follows_model(",
        "is_audited_generic(",
        "has_skip_stream(",
        "parallel_with_attention(",
        "rope_layers::rope_layers(",
        "router_input::router_input(",
        "block_sub_norms(",
        "learned_positions(",
        "weight_before_ffn(",
        "resolve_v_head_dim(",
        "resolve_attn_value_scale(",
        "ntk_alpha_scaled_rope_base(",
        "interleave_step_refusal(",
        "INTERLEAVE_STEP_IS_REQUIRED",
    ] {
        assert!(
            !src.contains(direct),
            "loader/model_config.rs calls `{direct}` directly; read it from `ArchFacts`"
        );
    }
}

/// Code only: the comments still name the tables they explain.
fn code_only(src: &str) -> String {
    src.lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The same for `Decoder::from_gguf`, which builds its tensor rows from
/// the CANONICAL name and `family` / `memory` from the raw one.
#[test]
fn the_decoder_loader_reads_the_tables_only_through_the_facts() {
    let src = code_only(include_str!("../loader/decoder_from_gguf.rs"));
    for direct in [
        "arch_tables",
        "from_tables(",
        "rope_finetuned::unrotated(",
        "resolve_profile(",
        "== \"gpt-oss\"",
        "NormSites::with_function(",
        "NormSites::for_arch(",
        "per_head_layer_norm_refusal(",
        "uses_per_head_scalar_qk_gain(",
        "uses_per_head_distinct_qk_norm(",
        "q_gate_interleaved(",
        "post_norm_pairing_refusal(",
        "shared_expert_sum_scale(",
        "weightless_embedding_norm(",
        "note_unread_layer_tensors(",
    ] {
        assert!(
            !src.contains(direct),
            "loader/decoder_from_gguf.rs calls `{direct}` directly; read it from `ArchFacts`"
        );
    }
    // Plan risk 1, in the order the loader reads them: the canonical
    // facts first, from the name `canonical_architecture` returned; the
    // raw facts from `general.architecture` itself.
    let canonical = src
        .find("ArchFacts::of(&arch)")
        .expect("tensor facts built from the canonical `arch`");
    assert!(src[..canonical].contains("canonical_architecture("));
    let raw = src
        .find("ArchFacts::of(\n            file.metadata_str(\"general.architecture\")")
        .expect("family / memory facts built from the raw name");
    assert!(raw > canonical);
}
