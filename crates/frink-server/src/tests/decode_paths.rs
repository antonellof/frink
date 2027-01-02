//! A generation through each engine and KV store, and its refusals.

use super::*;

#[test]
fn run_generation_rejects_out_of_vocab_tokens_instead_of_panicking() {
    let model = test_model();
    let result = run_generation(
        &model,
        "hello",
        &greedy_params(4),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    );
    assert!(matches!(
        result,
        Err(generate::DecodeError::TokenOutOfVocab { .. })
    ));
}

/// A pool that *could* serve this request but is momentarily fully
/// held is the server being behind: 503, and retrying is honest
/// advice because the blocks really do come back.
#[test]
fn run_generation_honors_an_exhausted_kv_pool_and_maps_it_to_a_503() {
    let model = test_model(); // 2 layers -> 2 blocks
    let prompt = String::from_utf8(vec![1u8, 2]).unwrap();
    let pool = Arc::new(Mutex::new(frink_core::cache::KvBlockPool::new(64, 2)));

    let holder_pool = Arc::clone(&pool);
    let holder = std::thread::spawn(move || {
        let mut held = frink_core::cache::KvCache::with_pool(1, 1, holder_pool, 0).unwrap();
        held.push(&[0.0], &[0.0]).unwrap(); // crosses into the second block
        std::thread::sleep(Duration::from_millis(200));
        drop(held);
    });
    std::thread::sleep(Duration::from_millis(15));

    let config = generate::KvPoolConfig {
        pool,
        queue_wait: Duration::ZERO,
        byte_budget: None,
    };
    let result = run_generation(
        &model,
        &prompt,
        &greedy_params(4),
        Some(&config),
        None,
        None,
        None,
        None,
        None,
        None,
    );
    assert!(matches!(
        result,
        Err(generate::DecodeError::KvPoolExhausted)
    ));

    let (status, _body) = decode_error_response(result.unwrap_err());
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    holder.join().unwrap();
}

/// The same endpoint, the same pool size, a request too big for the
/// *whole* pool: a 400 rather than a 503, because an idle server
/// refuses it identically and `Retry-After` would be a promise
/// nothing can keep.
///
/// Confirmed to FAIL when `generate`'s `pool_immovable_refusal`
/// check is removed: the status comes back 503.
#[test]
fn a_request_too_big_for_the_whole_pool_is_a_400_not_a_retryable_503() {
    let model = test_model(); // 2 layers
    let prompt = String::from_utf8(vec![1u8, 2]).unwrap();
    // One block, two layers: no schedule ever serves this.
    let pool = Arc::new(Mutex::new(frink_core::cache::KvBlockPool::new(64, 1)));
    let config = generate::KvPoolConfig {
        pool,
        queue_wait: Duration::ZERO,
        byte_budget: None,
    };

    let result = run_generation(
        &model,
        &prompt,
        &greedy_params(4),
        Some(&config),
        None,
        None,
        None,
        None,
        None,
        None,
    );
    let err = result.expect_err("one block cannot hold two layers' caches");
    assert!(
        matches!(
            &err,
            generate::DecodeError::KvBudgetExceeded { binding, .. }
                if *binding == frink_models::Ceiling::DeviceMemory.code()
        ),
        "expected an immovable device-memory refusal, got {err:?}"
    );
    let (status, _body) = decode_error_response(err);
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

/// A full admission queue is the server being behind, not the
/// client being wrong: 503, with the wait hint in the body (and the
/// `Retry-After` header stamped by `limits::retry_after`) and the
/// depth and cap named so an operator can tell a retry storm from a
/// single oversized request.
#[test]
fn decode_error_response_maps_a_full_queue_to_a_retryable_503() {
    let (status, Json(body)) = decode_error_response(generate::DecodeError::QueueFull {
        queued: 512,
        cap: 512,
    });
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["error"]["retry_after_seconds"], 1);
    let message = body["error"]["message"].as_str().expect("message");
    assert!(message.contains("512"), "{message}");
}

#[test]
fn decode_error_response_omits_a_retry_hint_for_an_unretryable_error() {
    let (_status, Json(body)) = decode_error_response(generate::DecodeError::TokenOutOfVocab {
        token: 99,
        vocab_size: 32,
    });
    assert!(
        body["error"]["retry_after_seconds"].is_null(),
        "retrying a prompt this model cannot tokenize never helps"
    );
}

#[test]
fn decode_error_response_maps_token_out_of_vocab_to_bad_request() {
    let (status, _body) = decode_error_response(generate::DecodeError::TokenOutOfVocab {
        token: 99,
        vocab_size: 32,
    });
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[test]
fn run_generation_succeeds_and_releases_blocks_when_the_pool_has_room() {
    let model = test_model(); // 2 layers
    let prompt = String::from_utf8(vec![1u8, 2]).unwrap();
    let pool = Arc::new(Mutex::new(frink_core::cache::KvBlockPool::new(64, 2)));
    let config = generate::KvPoolConfig {
        pool: pool.clone(),
        queue_wait: Duration::ZERO,
        byte_budget: None,
    };

    let produced = run_generation(
        &model,
        &prompt,
        &greedy_params(4),
        Some(&config),
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(produced.choices[0].finish, FinishReason::Length);
    assert_eq!(
        pool.lock().unwrap().free_blocks(),
        2,
        "a completed request must return its blocks to the pool"
    );
}

/// The core concurrency claim: two requests using the *same* `Arc<Model>`
/// must be able to run their (independent, per-call) KV caches
/// concurrently without interfering with each other or needing any
/// shared lock around the model itself.
#[tokio::test]
async fn concurrent_requests_against_the_same_model_do_not_interfere() {
    let model = Arc::new(test_model());
    let prompt = String::from_utf8(vec![1u8, 2]).unwrap();

    let mut handles = Vec::new();
    for _ in 0..8 {
        let model = Arc::clone(&model);
        let prompt = prompt.clone();
        handles.push(tokio::task::spawn_blocking(move || {
            run_generation(
                &model,
                &prompt,
                &greedy_params(6),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap()
        }));
    }

    let mut results = Vec::new();
    for h in handles {
        results.push(h.await.unwrap());
    }
    // Same prompt, same seed, same (greedy) sampling, same
    // immutable model -> every concurrent run must produce
    // identical output, proving no request's KV cache leaked into
    // another's.
    for r in &results[1..] {
        // `.0` is the per-choice `(finish_reason, text)` list and
        // `.1` the usage, so this one comparison covers both the
        // text and the reason it stopped.
        assert_eq!(r.choices, results[0].choices, "choices must match");
        assert_eq!(
            r.usage.prompt_tokens, results[0].usage.prompt_tokens,
            "prompt token count must match"
        );
        assert_eq!(
            r.usage.completion_tokens, results[0].usage.completion_tokens,
            "completion token count must match"
        );
    }
}

/// A real, minimal safetensors shard: JSON header (name -> real
/// dtype/shape/`data_offsets`) followed by the concatenated raw
/// F32 bytes -- exactly the format `ShardedSafetensors::open_index`
/// parses, hand-built here rather than depending on
/// `frink-models::kimi_loader`'s own private test helpers (not
/// visible across the crate boundary).
fn write_safetensors_shard(tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Vec<u8> {
    let mut header_entries = Vec::new();
    let mut data = Vec::new();
    for (name, shape, values) in tensors {
        let start = data.len();
        for v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len();
        let shape_str = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        header_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}"
            ));
    }
    let header = format!("{{{}}}", header_entries.join(","));
    let header_bytes = header.as_bytes();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(header_bytes);
    out.extend_from_slice(&data);
    out
}

/// Builds a small but completely real Kimi K3 checkpoint directory
/// on disk (real `model.safetensors.index.json` + shard bytes +
/// `tiktoken.model`, the exact file layout `frink-cli`'s
/// `run-kimi` command expects) and loads it through
/// `model::load_kimi_checkpoint_with_config` (the same real loading
/// logic `model::load()` uses for `FRINK_MODEL_PATH` pointing at a
/// directory, parametrized here only so the checkpoint can be small
/// -- see that function's doc comment). Shared by every test that
/// needs a real, loaded `KimiLoaded` rather than duplicating this
/// setup per test.
fn build_synthetic_kimi_loaded() -> model::KimiLoaded {
    use frink_models::config::{AttentionKind, KdaConfig, KimiHybridAttention, MlaConfig};
    use frink_models::kimi_loader::KimiRealHparams;
    use frink_moe::{GatingFunction, MoeLayerConfig};

    let hidden_dim = 8;
    let kda_num_heads = 2;
    let kda_head_dim = 3;
    let kda_proj = kda_num_heads * kda_head_dim;
    let conv_kernel = 4;
    let dense_intermediate = 5;
    // One token per byte value -- enough to round-trip a simple
    // ASCII prompt through the real tiktoken-format vocab below,
    // matching `kimi_generate`'s own test convention.
    let vocab_size = 256;
    let mla_num_heads = 1;
    let mla_q_lora_rank = 2;
    let mla_kv_lora_rank = 2;
    let mla_qk_nope_head_dim = 2;
    let mla_qk_rope_head_dim = 2;
    let mla_v_head_dim = 2;

    let model_cfg = frink_models::ModelConfig {
        kv_types: frink_core::kv_store::KvTypes::same(frink_core::kv_store::KvDtype::F32),
        flash_attn: Default::default(),
        flash_attn_forced_off: false,
        rope_layers: frink_models::rope_layers::RopeLayers::All,
        layer_shapes: frink_models::layer_shapes::LayerShapes::Uniform,
        name: "synthetic-kimi-server-test".into(),
        n_layers: 1,
        n_mtp_blocks: 0,
        hidden_dim,
        n_heads: 1,
        n_kv_heads: 1,
        head_dim: 4,
        v_head_dim: None,
        vocab_size,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-5,
        post_norm_eps: 1e-5,
        sliding_window: None,
        moe: MoeLayerConfig {
            expert_weights_scale: 1.0,
            routed_weight_before_ffn: false,
            n_experts: 1,
            n_experts_active: 1,
            n_shared_experts: 0,
            hidden_dim,
            expert_ffn_dim: 4,
            gating: GatingFunction::Sigmoid,
            norm_topk_prob: true,
            expert_group_count: None,
            expert_group_used_count: None,
            selection: frink_moe::SelectionRule::BiasAfterGating,
        },
        // Layer 0 is the sole dense leading layer, using KDA
        // attention (real Kimi K3's own layer-0 shape) -- the
        // 1-indexed `kda_layers`/`full_attn_layers` convention is
        // `ModelConfig::layer_attention_kind`'s, not this test's.
        n_dense_leading_layers: 1,
        moe_interleave_step: None,
        moe_latent: None,
        expert_ffn_per_layer: None,
        block_norms: frink_models::post_norm::BlockNorms::SANDWICH,
        value_experts: None,
        mudd: None,
        adapter_switch: None,
        norm_function: frink_models::norm::NormFunction::Rms,
        attention: AttentionKind::KimiHybrid(KimiHybridAttention {
            kda_layers: vec![1],
            full_attn_layers: vec![],
            mla: MlaConfig {
                num_heads: mla_num_heads,
                q_lora_rank: mla_q_lora_rank,
                kv_lora_rank: mla_kv_lora_rank,
                qk_nope_head_dim: mla_qk_nope_head_dim,
                qk_rope_head_dim: mla_qk_rope_head_dim,
                v_head_dim: mla_v_head_dim,
                use_output_gate: true,
                rope: None,
            },
            kda: KdaConfig {
                num_heads: kda_num_heads,
                head_dim: kda_head_dim,
                short_conv_kernel_size: conv_kernel,
                gate_lower_bound: -5.0,
                use_full_rank_gate: true,
            },
        }),
        rope_freqs: None,
        rope_attn_factor: 1.0,
        rope_attn_factor_swa: None,
        rope_dim: None,
        rope_dim_swa: None,
        head_dims_swa: None,
        rope_freqs_long: None,
        rope_freqs_short: None,
        rope_orig_ctx: None,
        rope_layout: frink_models::config::RopeLayout::Neox,
        qk_norm_style: frink_models::capability::QkNormStyle::WholeVector,
        swa_layers: frink_models::swa_layers::SwaLayers::All,
        attn_logit_softcap: None,
        final_logit_softcap: None,
        embedding_scale: None,
        residual_scale: None,
        normed_residual_scale: None,
        residual_form: frink_models::residual_form::ResidualForm::Sum,
        clamp_kqv: None,
        attn_temperature: None,
        mrope: None,
        keeps_every_row: None,
        text_position_embedding_rows: false,
        router_input: frink_models::router_input::RouterInput::NormedFfnInput,
        block_sub_norms: false,
        parallel_residual: false,
        learned_positions: false,
        attn_value_scale: None,
        alibi_max_bias: None,
        layer_loops: None,
        skip_stream: false,
        parallel_ssm: false,
        swa_chunked: false,
        weightless_qk_norm: frink_models::weightless_qk_norm::WeightlessQkNorm::Off,
        logit_multiplier: None,
        attention_scale: None,
        scales_query: false,
        rope_theta_swa: None,
        ffn_activation: frink_models::config::FfnActivation::Swiglu,
        best_effort_fields: std::borrow::Cow::Borrowed(&[
            "synthetic test config, not a real preset",
        ]),
    };
    let hp = KimiRealHparams {
        hidden_dim,
        kda_num_heads,
        kda_head_dim,
        mla_num_heads,
        mla_q_lora_rank,
        mla_kv_lora_rank,
        mla_qk_nope_head_dim,
        mla_qk_rope_head_dim,
        mla_v_head_dim,
        dense_intermediate_dim: dense_intermediate,
        moe_hidden_dim: hidden_dim,
        moe_intermediate_dim: 4,
        n_experts: 1,
        num_shared_experts: 0,
    };

    // Every real tensor name `kimi_loader::load_kimi_layer` (dense
    // FFN + KDA attention + block residual) and
    // `load_kimi_checkpoint` (top-level) actually read.
    let prefix = "language_model.model.layers.0";
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let push = |tensors: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
                name: String,
                shape: Vec<usize>,
                n: usize| {
        tensors.push((name, shape, vec![0.01f32; n]));
    };
    push(
        &mut tensors,
        format!("{prefix}.input_layernorm.weight"),
        vec![hidden_dim],
        hidden_dim,
    );
    push(
        &mut tensors,
        format!("{prefix}.post_attention_layernorm.weight"),
        vec![hidden_dim],
        hidden_dim,
    );
    push(
        &mut tensors,
        format!("{prefix}.self_attention_res_norm.weight"),
        vec![hidden_dim],
        hidden_dim,
    );
    push(
        &mut tensors,
        format!("{prefix}.self_attention_res_proj.weight"),
        vec![1, hidden_dim],
        hidden_dim,
    );
    push(
        &mut tensors,
        format!("{prefix}.mlp_res_norm.weight"),
        vec![hidden_dim],
        hidden_dim,
    );
    push(
        &mut tensors,
        format!("{prefix}.mlp_res_proj.weight"),
        vec![1, hidden_dim],
        hidden_dim,
    );
    push(
        &mut tensors,
        format!("{prefix}.self_attn.q_proj.weight"),
        vec![kda_proj, hidden_dim],
        kda_proj * hidden_dim,
    );
    push(
        &mut tensors,
        format!("{prefix}.self_attn.k_proj.weight"),
        vec![kda_proj, hidden_dim],
        kda_proj * hidden_dim,
    );
    push(
        &mut tensors,
        format!("{prefix}.self_attn.v_proj.weight"),
        vec![kda_proj, hidden_dim],
        kda_proj * hidden_dim,
    );
    push(
        &mut tensors,
        format!("{prefix}.self_attn.q_conv1d.weight"),
        vec![kda_proj, 1, conv_kernel],
        kda_proj * conv_kernel,
    );
    push(
        &mut tensors,
        format!("{prefix}.self_attn.k_conv1d.weight"),
        vec![kda_proj, 1, conv_kernel],
        kda_proj * conv_kernel,
    );
    push(
        &mut tensors,
        format!("{prefix}.self_attn.v_conv1d.weight"),
        vec![kda_proj, 1, conv_kernel],
        kda_proj * conv_kernel,
    );
    push(
        &mut tensors,
        format!("{prefix}.self_attn.A_log"),
        vec![kda_num_heads],
        kda_num_heads,
    );
    push(
        &mut tensors,
        format!("{prefix}.self_attn.f_a_proj.weight"),
        vec![kda_head_dim, hidden_dim],
        kda_head_dim * hidden_dim,
    );
    push(
        &mut tensors,
        format!("{prefix}.self_attn.f_b_proj.weight"),
        vec![kda_proj, kda_head_dim],
        kda_proj * kda_head_dim,
    );
    push(
        &mut tensors,
        format!("{prefix}.self_attn.dt_bias"),
        vec![kda_proj],
        kda_proj,
    );
    push(
        &mut tensors,
        format!("{prefix}.self_attn.b_proj.weight"),
        vec![kda_num_heads, hidden_dim],
        kda_num_heads * hidden_dim,
    );
    push(
        &mut tensors,
        format!("{prefix}.self_attn.g_proj.weight"),
        vec![kda_proj, hidden_dim],
        kda_proj * hidden_dim,
    );
    push(
        &mut tensors,
        format!("{prefix}.self_attn.o_norm.weight"),
        vec![kda_head_dim],
        kda_head_dim,
    );
    push(
        &mut tensors,
        format!("{prefix}.self_attn.o_proj.weight"),
        vec![hidden_dim, kda_proj],
        hidden_dim * kda_proj,
    );
    push(
        &mut tensors,
        format!("{prefix}.mlp.gate_proj.weight"),
        vec![dense_intermediate, hidden_dim],
        dense_intermediate * hidden_dim,
    );
    push(
        &mut tensors,
        format!("{prefix}.mlp.up_proj.weight"),
        vec![dense_intermediate, hidden_dim],
        dense_intermediate * hidden_dim,
    );
    push(
        &mut tensors,
        format!("{prefix}.mlp.down_proj.weight"),
        vec![hidden_dim, dense_intermediate],
        hidden_dim * dense_intermediate,
    );
    push(
        &mut tensors,
        "language_model.model.embed_tokens.weight".to_string(),
        vec![vocab_size, hidden_dim],
        vocab_size * hidden_dim,
    );
    push(
        &mut tensors,
        "language_model.lm_head.weight".to_string(),
        vec![vocab_size, hidden_dim],
        vocab_size * hidden_dim,
    );
    push(
        &mut tensors,
        "language_model.model.norm.weight".to_string(),
        vec![hidden_dim],
        hidden_dim,
    );
    push(
        &mut tensors,
        "language_model.model.output_attn_res_norm.weight".to_string(),
        vec![hidden_dim],
        hidden_dim,
    );
    push(
        &mut tensors,
        "language_model.model.output_attn_res_proj.weight".to_string(),
        vec![1, hidden_dim],
        hidden_dim,
    );

    // Unique per CALL, not per (pid, vocab_size). Both callers of
    // this helper use the same `vocab_size`, so keying on it gave
    // the two tests one directory -- and `fs::write` opens with
    // `O_TRUNC`, so one test rewriting the shard truncated it to
    // zero while the other's `frink-safetensors` MMAP of that
    // exact file was live. Touching a mapping past the end of its
    // file is SIGBUS, which kills the whole test binary rather than
    // failing one test, and only when the two happen to overlap --
    // so it showed up as an occasional unexplained CI crash.
    //
    // A counter and not a thread id: the harness reuses threads
    // across tests, so two sequential tests can share one.
    static FIXTURE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "frink_server_kimi_e2e_test_{}_{}",
        std::process::id(),
        FIXTURE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let shard_bytes = write_safetensors_shard(&tensors);
    std::fs::write(dir.join("shard0.safetensors"), &shard_bytes).unwrap();
    let map_entries: Vec<String> = tensors
        .iter()
        .map(|(name, ..)| format!("\"{name}\":\"shard0.safetensors\""))
        .collect();
    let index = format!("{{\"weight_map\":{{{}}}}}", map_entries.join(","));
    std::fs::write(dir.join("model.safetensors.index.json"), &index).unwrap();

    // A real tiktoken-format vocab file: one base64-encoded byte
    // plus its rank per line -- enough to round-trip an ASCII
    // prompt without needing the real 163584-entry Kimi K3 vocab.
    use base64::Engine;
    let vocab_lines: Vec<String> = (0..vocab_size as u32)
        .map(|b| {
            let b64 = base64::engine::general_purpose::STANDARD.encode([b as u8]);
            format!("{b64} {b}")
        })
        .collect();
    std::fs::write(dir.join("tiktoken.model"), vocab_lines.join("\n")).unwrap();

    let loaded = model::load_kimi_checkpoint_with_config(dir.to_str().unwrap(), model_cfg, hp)
        .expect("must load the synthetic Kimi checkpoint end to end");
    std::fs::remove_dir_all(&dir).ok();
    loaded
}

/// The real end-to-end proof for Kimi-through-the-server: a real
/// synthetic Kimi K3 checkpoint served through the exact same
/// `run_generation` entry point the HTTP handlers call for the
/// GGUF path. Proves the whole new plumbing end to end: directory-
/// shaped checkpoint loading, `KimiEngine`/`KimiTokenizer` wired
/// through the `Model` enum, and `generate::generate_engine`
/// producing real, bounded generated text.
#[test]
fn kimi_model_serves_real_text_end_to_end_via_run_generation() {
    let loaded = build_synthetic_kimi_loaded();
    let state = build_app_state(
        StartupModels {
            loaded: model::LoadedModel::Kimi(loaded),
            embedding: None,
            draft: None,
            sampling: Default::default(),
        },
        None,
        None,
        None,
        false,
        None,
        Arc::new(health::Detection::ready(health::probe_backends())),
    );
    let active = state.active().expect("a freshly built state has a model");
    assert_eq!(active.tokenizer_kind(), "kimi-tiktoken-bpe");
    assert!(!active.is_synthetic());

    let produced = run_generation(
        active.generative().unwrap(),
        "hi",
        &greedy_params(5),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .expect("a real Kimi checkpoint must generate without error");
    assert!(matches!(
        produced.choices[0].finish,
        FinishReason::Length | FinishReason::Stop
    ));
}

/// The THIRD decode path: `generate_engine`, which serves every
/// model that is not a `Decoder`.
///
/// This is where a constraint gets dropped without anyone noticing.
/// JSON mode was honoured on the `Decoder` path and silently not on
/// this one, because this path had no tokenizer to hand the mask.
/// A grammar must reach it too, and this checkpoint's vocabulary is
/// one token per byte value, so `root ::= "a"+` has exactly one
/// legal token (97) and the answer is decidable: all `a`, however
/// the random weights would otherwise have decoded.
///
/// The unconstrained run beside it is the vacuity check.
#[test]
fn a_grammar_constrains_the_engine_decode_path() {
    let loaded = build_synthetic_kimi_loaded();
    let state = build_app_state(
        StartupModels {
            loaded: model::LoadedModel::Kimi(loaded),
            embedding: None,
            draft: None,
            sampling: Default::default(),
        },
        None,
        None,
        None,
        false,
        None,
        Arc::new(health::Detection::ready(health::probe_backends())),
    );
    let active = state.active().expect("a freshly built state has a model");

    let run = |grammar: Option<&str>| {
        let mut params = greedy_params(6);
        params.grammar = grammar.map(|src| {
            Arc::new(
                frink_models::grammar::Grammar::from_str_with_root(src, "root")
                    .expect("test grammar parses"),
            )
        });
        run_generation(
            active.generative().unwrap(),
            "hi",
            &params,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
    };

    let produced = run(None).expect("the unconstrained run must serve");
    let unconstrained = produced.choices[0].text.clone();
    assert!(
        unconstrained.chars().any(|c| c != 'a'),
        "the unconstrained run produced only `a` ({unconstrained:?}), so the \
             constrained run below would prove nothing"
    );

    let produced =
        run(Some(r#"root ::= "a"+"#)).expect("a grammar this vocabulary can spell must serve");
    let one = produced.choices.into_iter().next().unwrap();
    let (finish, constrained) = (one.finish, one.text);
    assert!(
        !constrained.is_empty() && constrained.chars().all(|c| c == 'a'),
        "the engine decode path served text its grammar forbids ({constrained:?}): \
             the constraint was dropped between `generate_engine` and the sampler"
    );
    assert!(matches!(finish, FinishReason::Length | FinishReason::Stop));
}

/// Explicit proof of the "gate, don't paper over" design decision
/// (see `frink_models::engine`'s module docs): even when an operator configures
/// a KV block pool and/or prefix cache, a Kimi request must never
/// consult either -- `generate_engine`'s signature has no
/// parameter for them at all, so this isn't just an unexercised
/// code path, it's structurally impossible for a Kimi request to
/// touch them. Confirmed here by observing both are completely
/// untouched (pool blocks unchanged, cache stats unchanged) after a
/// real Kimi generation runs alongside both.
#[test]
fn kv_pool_and_prefix_cache_are_never_consulted_for_a_kimi_model() {
    let loaded = build_synthetic_kimi_loaded();
    let state = build_app_state(
        StartupModels {
            loaded: model::LoadedModel::Kimi(loaded),
            embedding: None,
            draft: None,
            sampling: Default::default(),
        },
        None,
        None,
        None,
        false,
        None,
        Arc::new(health::Detection::ready(health::probe_backends())),
    );

    let pool = Arc::new(Mutex::new(frink_core::cache::KvBlockPool::new(64, 4)));
    let kv_pool_config = generate::KvPoolConfig {
        pool: pool.clone(),
        queue_wait: Duration::ZERO,
        byte_budget: None,
    };
    let pc = Mutex::new(PrefixCache::new(4));

    run_generation(
        state
            .active()
            .expect("a freshly built state has a model")
            .generative()
            .unwrap(),
        "hi",
        &greedy_params(5),
        Some(&kv_pool_config),
        None,
        Some(&pc),
        None,
        None,
        None,
        None,
    )
    .expect("a real Kimi checkpoint must generate without error");

    assert_eq!(
        pool.lock().unwrap().free_blocks(),
        4,
        "the KV pool must be completely untouched by a Kimi request"
    );
    let stats = pc.lock().unwrap().stats();
    assert_eq!(
        stats.hits + stats.misses,
        0,
        "the prefix cache must never be consulted for a Kimi request"
    );
}
