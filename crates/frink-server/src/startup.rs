//! From the command line to a listening server.

use super::*;
use shutdown::shutdown_signal;

/// The `/admin/models` id of the checkpoint `FRINK_MODEL_PATH` names,
/// when discovery finds it. Matching on the resolved path rather than
/// on the filename keeps two same-named files in different directories
/// from claiming each other's id.
pub(crate) fn startup_model_id() -> Option<String> {
    let configured = std::env::var("FRINK_MODEL_PATH").ok()?;
    let configured = std::fs::canonicalize(&configured).ok()?;
    admin::discover(&admin::model_dirs())
        .into_iter()
        .find(|d| {
            std::fs::canonicalize(&d.path)
                .map(|p| p == configured)
                .unwrap_or(false)
        })
        .map(|d| d.id)
}

/// Builds the global rayon pool up front, on the main thread, with an
/// explicit width and QoS (see [`frink_core::threads`]).
///
/// Doing this from `main` rather than letting rayon build lazily is the
/// point: the first rayon call inside this server happens on a Tokio
/// `spawn_blocking` thread, so the workers used to inherit that thread's
/// QoS class -- which on macOS decides whether they land on performance
/// or efficiency cores.
pub(crate) fn init_cpu_pool() {
    match frink_core::threads::init_cpu_pool() {
        Some(n) => crate::srvlog::log(
            crate::srvlog::Level::Info,
            crate::srvlog::Sub::Cmn,
            "init",
            &format!(
                "rayon pool init, n_threads = {n} (perf cores {}; override with FRINK_CPU_THREADS)",
                frink_core::threads::perf_core_count()
            ),
        ),
        None => crate::srvlog::log(
            crate::srvlog::Level::Warn,
            crate::srvlog::Sub::Cmn,
            "init",
            "global rayon pool already built; leaving it alone",
        ),
    }
}

/// Prints the machine-readable ready line (see `frink_api::lifecycle`)
/// on stdout and flushes it.
///
/// This one line is what makes `--port 0` usable, and it deletes a whole
/// feature from any supervising process: no "is the port free" probe, no
/// `lsof` to work out whether an existing listener is a stale copy of
/// ourselves or a stranger's server, no dialog to explain the result.
/// The kernel picks the port and the child says what it got.
///
/// Shares stdout with the tracing subscriber on purpose -- a parent
/// reads stdout line by line and ignores anything that is not the ready
/// event, which `ServerReady::from_line` does for it.
pub(crate) fn announce_ready(addr: SocketAddr, scheme: &str) {
    use std::io::Write;
    let ready =
        frink_api::ServerReady::new(addr, scheme, env!("CARGO_PKG_VERSION"), std::process::id());
    let mut stdout = std::io::stdout().lock();
    let _ = writeln!(stdout, "{}", ready.to_line());
    let _ = stdout.flush();
}

/// Tokio worker threads. The default is one per logical core, which on a
/// 10-core M2 Pro means 10 async workers oversubscribing the same cores
/// the rayon decode pool needs. Serving work here is almost entirely I/O
/// plus `spawn_blocking` handoff, so a small fixed pool is enough.
pub(crate) fn tokio_worker_threads() -> usize {
    std::env::var("FRINK_TOKIO_WORKERS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|n| *n > 0)
        .unwrap_or(2)
}

/// Parses llama-server-style options and applies their environment
/// overrides before creating Tokio or Rayon worker threads. It then
/// brackets the async server lifecycle with journal records.
/// Install rustls' `ring` crypto provider as the process default.
///
/// `axum-server` is built with `tls-rustls-no-provider`, which
/// deliberately does NOT pick a backend -- see the comment on the
/// dependency in `Cargo.toml`. rustls then has no default provider, and
/// building a `ServerConfig` without one fails at ACCEPT time rather
/// than at compile time, which is the worst place for it to surface: a
/// server that started cleanly and refuses every TLS connection.
///
/// So this runs unconditionally at startup, not lazily in the TLS arm.
/// `install_default` returns `Err` if a provider is already installed,
/// which is not a failure -- it means something else got there first
/// and the invariant we care about (there IS a provider) already holds.
///
/// rustls deprecates this provider because `ring` has no post-quantum key
/// exchange. The other one, aws-lc-rs, needs a C toolchain to build, which
/// this workspace does without (see the crate's `Cargo.toml`).
#[allow(deprecated)]
pub(crate) fn install_ring_crypto_provider() {
    let _ = rustls::crypto::ring::default_provider().install_default();
}

/// Runs the server to completion.
///
/// Takes already-parsed arguments so the same library backs both the
/// `frink-server` binary and frink-cli's optional `serve` feature,
/// and neither front end can drift into its own startup logic.
pub fn run_server(args: ServerArgs) -> anyhow::Result<()> {
    if args.list_devices {
        frink_models::devices::print_available_devices();
        return Ok(());
    }
    apply_cli_overrides(&args)?;
    // After the flags lowered to it, before any request resolves.
    sampling_defaults::init_from_env()?;
    frink_models::expert_profile::keep_from_env().map_err(anyhow::Error::msg)?;
    cli::record_offload_ask(&args);

    // Before the model is loaded and before the port is bound: refuse
    // to be the second process holding weights on this host. Held for
    // the life of the process -- dropping it deregisters us.
    let _instance = {
        use frink_core::instance::{register, InstancePolicy};
        let policy = if args.allow_multiple_instances {
            InstancePolicy::Multi
        } else {
            InstancePolicy::from_env_or(InstancePolicy::Single)
        };
        let model = std::env::var("FRINK_MODEL_PATH").ok();
        register(
            "server",
            model.as_deref(),
            frink_core::instance::current_backend(),
            policy,
        )
        .map_err(|conflict| anyhow::anyhow!("{conflict}"))?
    };

    let journal = journal::Journal::from_env();
    crate::srvlog::srv(&format!(
        "lifecycle journal at {:?} (override with FRINK_JOURNAL_PATH)",
        journal.path()
    ));
    journal.append(&journal::Record::session_start(
        env!("CARGO_PKG_VERSION"),
        std::process::id(),
    ));
    journal::install_panic_hook(journal.clone());

    let mcp_config_path = args.mcp_config.clone();
    let agent_dirs = args.agent_dir.clone();
    let exit_on_stdin_close = args.exit_on_stdin_close
        || std::env::var("FRINK_EXIT_ON_STDIN_CLOSE")
            .map(|v| v == "1")
            .unwrap_or(false);

    // Before Tokio exists, so the decode pool's threads are not spawned
    // from (and do not inherit the QoS of) a blocking-pool thread.
    frink_core::weight_matrix::default_cpu_int_dot_on();
    init_cpu_pool();

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(tokio_worker_threads())
        .enable_all()
        .build()?;
    let result = runtime.block_on(run(mcp_config_path, agent_dirs, exit_on_stdin_close));

    // The process ends here without dropping its model.
    frink_models::expert_profile::write_all();

    let reason = match &result {
        Ok(()) => "normal".to_string(),
        Err(e) => e.to_string(),
    };
    journal.append(&journal::Record::session_exit(reason));

    // Dropping the runtime instead would wait for blocking tasks, and
    // the stdin watcher parks in a blocking read that may never return
    // (a terminal keeps stdin open forever). The serving future has
    // already finished by here, so nothing useful is being abandoned.
    runtime.shutdown_background();

    result
}

pub(crate) async fn run(
    mcp_config_path: Option<PathBuf>,
    agent_dirs: Vec<PathBuf>,
    exit_on_stdin_close: bool,
) -> anyhow::Result<()> {
    // `try_init`, not `init`. As a library this runs inside a process
    // that may already have a subscriber: frink-cli installs one
    // before it dispatches, so `frink serve` would panic on startup
    // with "a global default trace dispatcher has already been set".
    // Losing the race is not an error, it means logging is configured.
    let _ = tracing_subscriber::fmt::try_init();

    // Fail-closed listener check, before anything else (including
    // loading the model, so a misconfigured bind fails fast rather than
    // after however long that takes): refuse to start bound to a
    // non-loopback address with no API key configured, unless the
    // operator has explicitly opted into that via
    // FRINK_ALLOW_UNAUTHENTICATED_REMOTE=1 -- see
    // `security::check_bind_authorization`'s doc comment for why an
    // address that doesn't even parse as loopback is treated the same
    // as a confirmed non-loopback one.
    let addr = std::env::var("FRINK_ADDR").unwrap_or_else(|_| "127.0.0.1:8383".to_string());
    let api_keys = api_keys::KeyRing::from_env()
        .map_err(anyhow::Error::msg)?
        .map(Arc::new);
    let allow_unauthenticated_remote = std::env::var("FRINK_ALLOW_UNAUTHENTICATED_REMOTE")
        .map(|v| v == "1")
        .unwrap_or(false);
    if let Err(msg) =
        security::check_bind_authorization(&addr, api_keys.is_some(), allow_unauthenticated_remote)
    {
        anyhow::bail!(msg);
    }

    let agents = agent_sessions::from_startup(&agent_dirs, &addr, api_keys.clone())
        .map_err(anyhow::Error::msg)?;
    if let Some(agents) = &agents {
        agent_sessions::end_at_signal(agents)?;
    }

    // Loaded before the generation model, so a bad path fails the
    // start rather than the first `/v1/embeddings` request. This is the
    // SIDE-CAR: a second checkpoint beside a generative one. An encoder
    // at `FRINK_MODEL_PATH` needs none of this -- it goes through
    // `model::load()` below like any other checkpoint and becomes the
    // active model.
    let embedding_model = load_embedding_model()?;

    let model::Checkpoint {
        model: mut loaded,
        sampling,
    } = model::load()?;
    match &loaded {
        model::LoadedModel::Gguf(g) => tracing::info!(
            "loaded GGUF model '{}' (synthetic={}, tokenizer={})",
            g.decoder.config.name,
            g.is_synthetic,
            g.tokenizer.kind()
        ),
        model::LoadedModel::Kimi(k) => tracing::info!(
            "loaded Kimi K3 checkpoint (tokenizer={} base tokens)",
            k.tokenizer.vocab_size()
        ),
        model::LoadedModel::Mla(m) => tracing::info!(
            "loaded MLA GGUF '{}' (tokenizer={})",
            m.name,
            m.tokenizer.kind()
        ),
        model::LoadedModel::Gemma4(m) => tracing::info!(
            "loaded {} GGUF '{}' (tokenizer={})",
            m.engine.hp.family(),
            m.name,
            m.tokenizer.kind()
        ),
        model::LoadedModel::MlaDsa(g) => tracing::info!(
            "loaded {} GGUF '{}' (tokenizer={})",
            g.engine.hp.name,
            g.name,
            g.tokenizer.kind()
        ),
        model::LoadedModel::Inkling2(m) => tracing::info!(
            "loaded Inkling 2 GGUF '{}' (tokenizer={})",
            m.name,
            m.tokenizer.kind()
        ),
        model::LoadedModel::Deepseek4(m) => tracing::info!(
            "loaded DeepSeek-V4 GGUF '{}' (tokenizer={}, experts {})",
            m.name,
            m.tokenizer.kind(),
            if m.engine.expert_store().is_some() {
                "streamed"
            } else {
                "resident"
            }
        ),
        model::LoadedModel::Zaya1(m) => tracing::info!(
            "loaded ZAYA1 GGUF '{}' (tokenizer={}, experts {})",
            m.name,
            m.tokenizer.kind(),
            if m.engine.expert_store().is_some() {
                "streamed"
            } else {
                "resident"
            }
        ),
        model::LoadedModel::Metis16(m) => tracing::info!(
            "loaded Metis 1.6 GGUF '{}' (tokenizer={}, experts {})",
            m.name,
            m.tokenizer.kind(),
            if m.engine.expert_store().is_some() {
                "streamed"
            } else {
                "resident"
            }
        ),
        model::LoadedModel::Nemochonk(m) => tracing::info!(
            "loaded NemoChonk GGUF '{}' (tokenizer={}, experts {})",
            m.name,
            m.tokenizer.kind(),
            if m.engine.expert_store().is_some() {
                "streamed"
            } else {
                "resident"
            }
        ),
        model::LoadedModel::Qwen4exp(m) => tracing::info!(
            "loaded Qwen4 GGUF '{}' (tokenizer={}, experts {})",
            m.name,
            m.tokenizer.kind(),
            if m.engine.expert_store().is_some() {
                "streamed"
            } else {
                "resident"
            }
        ),
        model::LoadedModel::Glm5Next(m) => tracing::info!(
            "loaded GLM-5.3-Flash GGUF '{}' (tokenizer={}, experts {})",
            m.name,
            m.tokenizer.kind(),
            if m.engine.expert_store().is_some() {
                "streamed"
            } else {
                "resident"
            }
        ),
        // `model::load_encoder_checkpoint` has already logged the
        // dimensions, the pooling rule and which endpoint serves it.
        model::LoadedModel::Encoder(_) => {}
    }
    // Opt-in VRAM budget for GPU-resident MoE experts. When unset but
    // Metal is active, default to a large budget so routed experts that
    // have Metal-capable quants run via `run_expert_placed` (Metal
    // matvec) instead of staying on CPU after Metal attention. Explicit
    // `FRINK_GPU_VRAM_BUDGET_BYTES=0` keeps the historical all-CPU MoE
    // placement. CUDA builds still require an explicit budget (Vast /
    // multi-GPU hosts vary too much for a safe default).
    let metal_default_moe_budget = {
        #[cfg(feature = "metal")]
        {
            frink_core::metal_dense_enabled()
                && std::env::var("FRINK_GPU_VRAM_BUDGET_BYTES").is_err()
        }
        #[cfg(not(feature = "metal"))]
        {
            false
        }
    };
    if let Ok(budget_str) = std::env::var("FRINK_GPU_VRAM_BUDGET_BYTES") {
        let budget: u64 = budget_str
            .parse()
            .expect("FRINK_GPU_VRAM_BUDGET_BYTES must be a non-negative integer");
        match &mut loaded {
            model::LoadedModel::Gguf(g) => {
                tracing::info!(
                    "GPU expert placement enabled: {budget} byte VRAM budget for routed experts \
                     (CUDA and/or Metal matvecs when built with the matching feature)"
                );
                g.decoder.gpu_vram_budget_bytes = Some(budget);
            }
            model::LoadedModel::Kimi(_) => {
                tracing::warn!(
                    "FRINK_GPU_VRAM_BUDGET_BYTES is set but the loaded model is Kimi K3 -- not \
                     supported yet (its MoE stack isn't wired to PlacementPlan), ignoring"
                );
            }
            model::LoadedModel::Mla(_) => {
                tracing::warn!(
                    "FRINK_GPU_VRAM_BUDGET_BYTES is set but the loaded model is MLA -- dense \
                     FFN path only today; ignoring expert VRAM budget"
                );
            }
            model::LoadedModel::Gemma4(_) => {
                tracing::warn!(
                    "FRINK_GPU_VRAM_BUDGET_BYTES is set but the loaded model is Gemma4 -- \
                     ignoring expert VRAM budget"
                );
            }
            model::LoadedModel::MlaDsa(m) => {
                tracing::warn!(
                    "FRINK_GPU_VRAM_BUDGET_BYTES is set but the loaded model is {} -- \
                     GPU expert placement not wired yet; ignoring",
                    m.engine.hp.name
                );
            }
            // Refused, not warned: the Inkling 2 engine places its own
            // matvecs (on Metal with `-ngl all`, #693) and never reads a
            // budget, so the setting names placement that cannot happen.
            model::LoadedModel::Inkling2(_) => anyhow::bail!(
                "FRINK_GPU_VRAM_BUDGET_BYTES is set but the loaded model runs on the Inkling 2 \
                 engine, which does not place experts by budget (-ngl all puts its projections \
                 on Metal, -ngl 0 keeps everything on the CPU). Unset it."
            ),
            model::LoadedModel::Deepseek4(_) => anyhow::bail!(
                "FRINK_GPU_VRAM_BUDGET_BYTES is set but the loaded model runs on the DeepSeek-V4 \
                 engine, which runs whole on Metal (-ngl all, #1110) or whole on the CPU (-ngl 0) \
                 and places no expert by budget. Unset it; FRINK_EXPERT_CACHE_BYTES bounds its \
                 experts' host memory on the CPU."
            ),
            host @ (model::LoadedModel::Zaya1(_) | model::LoadedModel::Metis16(_)) => anyhow::bail!(
                "FRINK_GPU_VRAM_BUDGET_BYTES is set but the loaded model runs on the {} engine, \
                 which runs on the host CPU only (#1212). Unset it; FRINK_EXPERT_CACHE_BYTES \
                 bounds its experts' host memory.",
                crate::activate::dedicated_engine_name(host).unwrap_or_default()
            ),
            model::LoadedModel::Nemochonk(_) => anyhow::bail!(
                "FRINK_GPU_VRAM_BUDGET_BYTES is set but the loaded model runs on the NemoChonk \
                 engine, which runs on the host CPU only (#538). Unset it; \
                 FRINK_EXPERT_CACHE_BYTES bounds its experts' host memory."
            ),
            model::LoadedModel::Qwen4exp(_) => anyhow::bail!(
                "FRINK_GPU_VRAM_BUDGET_BYTES is set but the loaded model runs on the Qwen4 \
                 engine, which runs whole on Metal (-ngl all) or whole on the CPU (-ngl 0, #1086) and \
                 places no expert by budget. Unset it; FRINK_EXPERT_CACHE_BYTES bounds its \
                 experts' host memory on the CPU."
            ),
            model::LoadedModel::Glm5Next(_) => anyhow::bail!(
                "FRINK_GPU_VRAM_BUDGET_BYTES is set but the loaded model runs on the GLM-5.3-Flash \
                 engine, which runs whole on Metal (-ngl all) or whole on the CPU (-ngl 0, #1100) \
                 and places no expert by budget. Unset it; FRINK_EXPERT_CACHE_BYTES bounds its \
                 experts' host memory on the CPU."
            ),
            model::LoadedModel::Encoder(_) => {
                tracing::warn!(
                    "FRINK_GPU_VRAM_BUDGET_BYTES is set but the loaded model is an encoder -- \
                     it has no routed experts to place; ignoring"
                );
            }
        }
    } else if metal_default_moe_budget {
        // ~64 GiB sentinel: place as many experts as the planner allows;
        // Metal unified memory makes a hard VRAM split less meaningful
        // than on discrete CUDA cards.
        const METAL_DEFAULT_MOE_BUDGET: u64 = 64 * 1024 * 1024 * 1024;
        if let model::LoadedModel::Gguf(g) = &mut loaded {
            tracing::info!(
                "Metal MoE expert placement default-on ({METAL_DEFAULT_MOE_BUDGET} byte budget); \
                 set FRINK_GPU_VRAM_BUDGET_BYTES=0 to force CPU experts"
            );
            g.decoder.gpu_vram_budget_bytes = Some(METAL_DEFAULT_MOE_BUDGET);
        }
    }
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    {
        if frink_core::cuda_dense_enabled() {
            tracing::info!(
                "CUDA dense matvec enabled for WeightMatrix::apply \
                 (FRINK_CUDA=0|cpu forces CPU; weight buffers stay resident after first upload)"
            );
        } else {
            tracing::info!(
                "CUDA dense matvec disabled (FRINK_CUDA); dense decode uses CPU or Metal"
            );
        }
    }
    #[cfg(feature = "metal")]
    {
        if frink_core::metal_dense_enabled() {
            tracing::info!(
                "Metal dense matvec enabled for WeightMatrix::apply \
                 (FRINK_METAL=0|cpu forces CPU; weight buffers stay resident after first upload)"
            );
            if frink_metal::attn::metal_attn_enabled() {
                tracing::info!(
                    "Metal fused attention enabled where a model's layers allow it \
                     (FRINK_METAL_ATTN=0 is the unfused path)"
                );
            }
            tracing::info!(
                "Metal greedy GPU argmax: temperature<=0 folds \
                 final_norm+lm_head+argmax into the dense stack"
            );
        } else {
            tracing::info!("Metal dense matvec disabled (FRINK_METAL); dense decode uses CPU");
        }
    }
    // Both env vars are required together to enable pooling; unset ->
    // caches keep their original unbounded-per-request growth. This
    // mirrors the FRINK_API_KEY / FRINK_RATE_LIMIT_PER_MINUTE
    // pattern below: opt-in, off by default.
    //
    // Block count can be set explicitly (`FRINK_KV_POOL_BLOCKS` +
    // `FRINK_KV_POOL_BLOCK_SIZE`) or derived from a byte budget
    // (`FRINK_KV_BYTE_BUDGET` + `FRINK_KV_POOL_BLOCK_SIZE`, GGUF
    // models only). `FRINK_KV_POOL_BLOCKS` and
    // `FRINK_KV_BYTE_BUDGET` are mutually exclusive.
    let blocks_env = std::env::var("FRINK_KV_POOL_BLOCKS");
    let block_size_env = std::env::var("FRINK_KV_POOL_BLOCK_SIZE");
    let byte_budget_env = std::env::var("FRINK_KV_BYTE_BUDGET");
    if blocks_env.is_ok() && byte_budget_env.is_ok() {
        panic!(
            "FRINK_KV_POOL_BLOCKS and FRINK_KV_BYTE_BUDGET are mutually exclusive \
             (set one block-count source plus FRINK_KV_POOL_BLOCK_SIZE, or neither to disable)"
        );
    }
    let kv_pool = match (blocks_env, block_size_env, byte_budget_env) {
        (Ok(blocks), Ok(block_size), Err(_)) => {
            let total_blocks: usize = blocks
                .parse()
                .expect("FRINK_KV_POOL_BLOCKS must be a positive integer");
            let block_size: usize = block_size
                .parse()
                .expect("FRINK_KV_POOL_BLOCK_SIZE must be a positive integer");
            // Optional and independent of the two above: how long a
            // request retries before giving up when the pool is
            // momentarily exhausted, instead of rejecting on the very
            // first failed attempt. Zero (the default if unset)
            // preserves the original reject-immediately behavior.
            let queue_wait_ms: u64 = std::env::var("FRINK_KV_POOL_QUEUE_TIMEOUT_MS")
                .ok()
                .map(|v| {
                    v.parse()
                        .expect("FRINK_KV_POOL_QUEUE_TIMEOUT_MS must be a non-negative integer")
                })
                .unwrap_or(0);
            tracing::info!(
                "KV cache block pool enabled: {total_blocks} blocks x {block_size} positions \
                 each, shared across all concurrent requests, {queue_wait_ms}ms admission queue wait"
            );
            Some(generate::KvPoolConfig {
                pool: Arc::new(Mutex::new(KvBlockPool::new(block_size, total_blocks))),
                queue_wait: Duration::from_millis(queue_wait_ms),
                byte_budget: None,
            })
        }
        (Err(_), Ok(block_size), Ok(byte_budget)) => {
            let block_size: usize = block_size
                .parse()
                .expect("FRINK_KV_POOL_BLOCK_SIZE must be a positive integer");
            let budget: u64 = byte_budget
                .parse()
                .expect("FRINK_KV_BYTE_BUDGET must be a positive integer");
            let cfg = match &loaded {
                model::LoadedModel::Gguf(g) => &g.decoder.config,
                model::LoadedModel::Kimi(_)
                | model::LoadedModel::Mla(_)
                | model::LoadedModel::Gemma4(_)
                | model::LoadedModel::MlaDsa(_)
                | model::LoadedModel::Inkling2(_)
                | model::LoadedModel::Deepseek4(_)
                | model::LoadedModel::Nemochonk(_)
                | model::LoadedModel::Zaya1(_)
                | model::LoadedModel::Metis16(_)
                | model::LoadedModel::Qwen4exp(_)
                | model::LoadedModel::Glm5Next(_)
                | model::LoadedModel::Encoder(_) => {
                    panic!(
                        "FRINK_KV_BYTE_BUDGET requires a GGUF decoder model \
                         (set FRINK_MODEL_PATH to a generic-decoder .gguf file)"
                    );
                }
            };
            let bytes_per_block = block_size
                * cfg.kv_heads_all_layers()
                * (cfg.head_dim + cfg.v_head_dim())
                * std::mem::size_of::<f32>();
            assert!(
                bytes_per_block > 0,
                "derived KV block byte size must be positive (check model config and block size)"
            );
            let total_blocks = (budget as usize / bytes_per_block).max(1);
            let queue_wait_ms: u64 = std::env::var("FRINK_KV_POOL_QUEUE_TIMEOUT_MS")
                .ok()
                .map(|v| {
                    v.parse()
                        .expect("FRINK_KV_POOL_QUEUE_TIMEOUT_MS must be a non-negative integer")
                })
                .unwrap_or(0);
            tracing::info!(
                "KV cache block pool enabled from byte budget: {budget} bytes / \
                 {bytes_per_block} bytes per block ({block_size} positions x {} layers) -> \
                 {total_blocks} blocks, {queue_wait_ms}ms admission queue wait",
                cfg.n_layers
            );
            Some(generate::KvPoolConfig {
                pool: Arc::new(Mutex::new(KvBlockPool::new(block_size, total_blocks))),
                queue_wait: Duration::from_millis(queue_wait_ms),
                byte_budget: Some(generate::KvByteBudget {
                    budget_bytes: budget,
                    bytes_per_block: bytes_per_block as u64,
                }),
            })
        }
        (Err(_), Err(_), Err(_)) => None,
        (Err(_), Ok(_), Err(_)) => panic!(
            "FRINK_KV_POOL_BLOCK_SIZE requires FRINK_KV_POOL_BLOCKS or FRINK_KV_BYTE_BUDGET \
             (or unset all three to disable KV cache pooling)"
        ),
        (Ok(_), Ok(_), Ok(_)) => {
            unreachable!("FRINK_KV_POOL_BLOCKS and FRINK_KV_BYTE_BUDGET are mutually exclusive")
        }
        (Ok(_), Err(_), _) | (Err(_), Err(_), Ok(_)) => panic!(
            "FRINK_KV_POOL_BLOCKS/FRINK_KV_BYTE_BUDGET and FRINK_KV_POOL_BLOCK_SIZE must be \
             set together (or neither, to disable KV cache pooling)"
        ),
    };
    // Paged KV: per-layer shared page storage rather than a private
    // contiguous buffer per request. Refused alongside the pool and the
    // prefix cache rather than silently preferred over either -- an
    // operator who set two of these meant one of them, and picking for
    // them is how a deployment ends up not running what it thinks.
    let paged_kv = match (
        std::env::var("FRINK_PAGED_KV_BLOCKS"),
        std::env::var("FRINK_PAGED_KV_BLOCK_SIZE"),
    ) {
        (Ok(blocks), Ok(block_size)) => {
            assert!(
                kv_pool.is_none(),
                "FRINK_PAGED_KV_BLOCKS and FRINK_KV_POOL_BLOCKS/FRINK_KV_BYTE_BUDGET are \
                 mutually exclusive: both bound the same KV memory, by different means. \
                 Set one."
            );
            // Paged KV used to be refused here on any GPU backend,
            // because it returned fluent wrong tokens on Metal: the
            // prefill left K/V on the device and filled the host cache
            // with `KvCache::advance_len` placeholders, and the paged
            // prefill then copied those placeholders into the page
            // store. The decode that followed attended over a prompt
            // the model never saw.
            //
            // Fixed in `frink_models::Decoder`, which now downloads
            // the real rows for the caller that reads them, and pinned
            // on hardware by `paged_metal_parity` -- greedy ids
            // identical between paged and contiguous KV on a dense
            // model, an MoE model and a sliding-window model.
            let blocks_per_layer: usize = blocks
                .parse()
                .expect("FRINK_PAGED_KV_BLOCKS must be a positive integer");
            let block_size: usize = block_size
                .parse()
                .expect("FRINK_PAGED_KV_BLOCK_SIZE must be a positive integer");
            let gguf = match &loaded {
                model::LoadedModel::Gguf(g) => g,
                _ => panic!(
                    "FRINK_PAGED_KV_BLOCKS requires a GGUF decoder model \
                     (set FRINK_MODEL_PATH to a generic-decoder .gguf file)"
                ),
            };
            let cfg = &gguf.decoder.config;
            let queue_wait_ms: u64 = std::env::var("FRINK_KV_POOL_QUEUE_TIMEOUT_MS")
                .ok()
                .map(|v| {
                    v.parse()
                        .expect("FRINK_KV_POOL_QUEUE_TIMEOUT_MS must be a non-negative integer")
                })
                .unwrap_or(0);
            tracing::info!(
                "Paged KV enabled: {blocks_per_layer} blocks x {block_size} positions per \
                 layer across {} layers, shared by all concurrent requests, \
                 {queue_wait_ms}ms admission queue wait",
                cfg.n_layers
            );
            // Prefix sharing rides on the same switch: paged KV is
            // what makes it possible at all, since sharing means two
            // sequences pointing at one page rather than one of them
            // holding a copy.
            let radix = Some(Arc::new(Mutex::new(
                crate::policy::radix::SaltedRadix::new(block_size),
            )));
            // The anchor: the position an agentic turn will come back
            // to. Resolved ONCE here, from the served checkpoint's own
            // family and its own tokenizer, because it has to be a
            // single token id for the slide to recognize it on the hot
            // path for nothing. A checkpoint whose opener is more than
            // one token, or whose family has no opener at all (harmony
            // opens a call with an ordinary channel header), simply gets
            // no anchors and the slide follows the cursor.
            let anchor_token = crate::policy::anchor::resolve_anchor_token(
                crate::policy::parser::ToolCallFormat::infer(
                    &std::env::var("FRINK_MODEL_PATH").unwrap_or_default(),
                )
                .opener(),
                |text| {
                    gguf.tokenizer
                        .encode(text, SpecialTokens::Parse)
                        .into_iter()
                        .map(|t| t as u32)
                        .collect()
                },
            );
            if let Some(id) = anchor_token {
                tracing::info!(
                    "Paged KV window slide: tool-call anchor is token {id}, so a turn's \
                     window stops short of where its next turn rejoins"
                );
            }
            let slide_interval: usize = std::env::var("FRINK_PAGED_KV_SLIDE_INTERVAL")
                .ok()
                .map(|v| {
                    v.parse()
                        .expect("FRINK_PAGED_KV_SLIDE_INTERVAL must be a positive integer")
                })
                .unwrap_or(crate::policy::pool_budget::DEFAULT_SWA_EVICTION_INTERVAL);
            if let Some(window) = cfg.uniform_sliding_window() {
                tracing::info!(
                    "Paged KV window slide enabled: every layer slides by {window} every \
                     {slide_interval} decode steps, so a request holds its prompt and a \
                     window rather than its whole context"
                );
            } else if cfg.kv_block_window().is_some() {
                tracing::info!(
                    "Paged KV window slide NOT enabled: this model has full-attention layers, \
                     and a page group holds one block in every layer"
                );
            }
            Some(generate::PagedKvConfig {
                // Per layer, because a per-layer-shape model's layers do
                // not all cache the same width (`layer_shapes`).
                store: Arc::new(cfg.new_paged_kv(block_size, blocks_per_layer)),
                queue_wait: Duration::from_millis(queue_wait_ms),
                radix,
                anchor_token,
                slide_interval,
            })
        }
        (Err(_), Err(_)) => None,
        _ => panic!(
            "FRINK_PAGED_KV_BLOCKS and FRINK_PAGED_KV_BLOCK_SIZE must be set together \
             (or neither, to disable paged KV)"
        ),
    };
    // Mutually exclusive with kv_pool (see generate::generate's doc
    // comment on why a pool-backed cache can't safely be restored from
    // a prefix-cache clone): if both are set, the KV pool wins and
    // prefix caching is simply never consulted -- generate() already
    // enforces this per-request, so this is a heads-up for the
    // operator, not a hard failure.
    let prefix_cache = std::env::var("FRINK_PREFIX_CACHE_ENTRIES").ok().map(|v| {
        let max_entries: usize = v
            .parse()
            .expect("FRINK_PREFIX_CACHE_ENTRIES must be a positive integer");
        if kv_pool.is_some() {
            tracing::warn!(
                "FRINK_PREFIX_CACHE_ENTRIES is set but so is the KV pool -- prefix \
                     caching will never be consulted while a KV pool is configured"
            );
        }
        // A hard refusal rather than the warning above, because the
        // outcome is worse than "never consulted": `PrefixCache` stores
        // `Vec<KvCache>` snapshots, and a paged request has none to
        // give, so every store would be skipped and every lookup miss.
        // An operator would see a prefix cache configured, reporting
        // zero hits forever, with nothing saying why.
        assert!(
            paged_kv.is_none(),
            "FRINK_PREFIX_CACHE_ENTRIES and FRINK_PAGED_KV_BLOCKS are mutually exclusive: \
             the prefix cache stores contiguous KV snapshots, which a paged request does not \
             produce, so the cache could never hit. Set one."
        );
        tracing::info!(
            "KV-prefix cache enabled: up to {max_entries} stored prefixes, shared across \
                 all requests"
        );
        Arc::new(Mutex::new(PrefixCache::new(max_entries)))
    });
    if let Some(reason) =
        dedicated_engine_kv_refusal(&loaded, kv_pool.is_some(), prefix_cache.is_some())
    {
        anyhow::bail!(reason);
    }
    // Asked for and not servable is a refusal, never a warning
    // (ADR 0005: a flag accepted but not honoured is an error).
    if let Some(reason) = continuous_batching_refusal(
        continuous_batching_env() == Some(true),
        matches!(loaded, model::LoadedModel::Gguf(_)),
        kv_pool.is_some(),
        prefix_cache.is_some(),
        paged_kv.is_some(),
    ) {
        anyhow::bail!(reason);
    }
    let enable_cb =
        resolve_continuous_batching_enabled(&loaded, &kv_pool, &prefix_cache, &paged_kv);
    if let Ok(n) = std::env::var("FRINK_CHUNKED_PREFILL") {
        if let Ok(chunk) = n.parse::<usize>() {
            if chunk > 0 {
                tracing::info!("chunked prefill enabled: {chunk} tokens per forward_batch chunk");
            }
        }
    }
    if matches!(
        std::env::var("FRINK_CPU_KV_OFFLOAD").ok().as_deref(),
        Some("1")
    ) {
        tracing::warn!(
            "FRINK_CPU_KV_OFFLOAD=1: syncing Metal KV to host after each decode step \
             (minimal spill; full layer offload still planned)"
        );
    }

    let mcp = match mcp_config_path {
        Some(path) => {
            let loaded = mcp::load_mcp_config(&path)?;
            tracing::info!(
                "MCP config loaded from {} ({} server(s); invocation not wired yet)",
                loaded.path,
                loaded.servers.len()
            );
            Some(loaded)
        }
        None => None,
    };

    // Started before the router is built so the probe overlaps with
    // binding the port: by the time a client can ask, it has usually
    // already landed.
    let detection = health::Detection::spawn();
    // Loaded and checked against the startup model before the port is
    // bound: a drafter that cannot serve is a refusal, not a warning.
    let draft = server_draft::from_env(&loaded, paged_kv.is_some(), prefix_cache.is_some())?;
    // `--mmproj`, under the same rule: checked against the startup
    // model and everything it cannot run beside, before the port.
    media::install(
        &loaded,
        media::Conflicts {
            draft: draft.as_ref().is_some_and(|d| d.model.is_some()),
        },
    )?;

    let mut state = build_app_state(
        StartupModels {
            loaded,
            embedding: embedding_model,
            draft,
            sampling,
        },
        kv_pool,
        paged_kv,
        prefix_cache,
        enable_cb,
        mcp,
        detection,
    );
    state.api_keys = api_keys.clone();
    state.agents = agents.clone();
    let state = Arc::new(state);

    // Paths come from `frink_api::routes` rather than string literals
    // so the UI, `frink chat` and this router cannot disagree about
    // what the surface is.
    use frink_api::routes;

    // Frink Studio is a separate app served by its own dev/static
    // server (see `ui/` at the repository root); it reaches this
    // process over the public HTTP API like any other client, so there
    // is nothing to mount here and `/` stays a 404.
    let public = Router::new().route(routes::HEALTH, get(health));

    let mut protected = protected_routes(&state);

    // Both off by default; set the corresponding env var to enable.
    // route_layer (not layer) so these apply only to the routes above,
    // never to /health, which stays reachable for liveness/readiness
    // probes regardless of auth or rate-limit configuration.
    if let Some(keys) = api_keys {
        tracing::info!("API key auth enabled ({} keys)", keys.len());
        protected = protected.route_layer(axum::middleware::from_fn_with_state(
            keys,
            limits::require_api_key,
        ));
    }
    if let Ok(rpm) = std::env::var("FRINK_RATE_LIMIT_PER_MINUTE") {
        let rpm: u32 = rpm
            .parse()
            .expect("FRINK_RATE_LIMIT_PER_MINUTE must be a positive integer");
        tracing::info!("rate limiting enabled: {rpm} requests/minute (global)");
        let limiter = Arc::new(limits::RateLimiter::per_minute(rpm));
        protected = protected.route_layer(axum::middleware::from_fn_with_state(
            limiter,
            limits::rate_limit,
        ));
    }
    // Off by default; set FRINK_CORS_ORIGINS (comma-separated exact
    // origins) to enable. No wildcard support by design -- see
    // `security::parse_cors_origins`'s doc comment. Added last (so it's
    // the outermost route_layer, run before auth/rate-limiting): a CORS
    // preflight (OPTIONS) request carries no Authorization header and
    // is answered directly by `CorsLayer` itself, so it must not be
    // blocked by the auth/rate-limit layers underneath.
    if let Ok(spec) = std::env::var("FRINK_CORS_ORIGINS") {
        let origins = security::parse_cors_origins(&spec)
            .unwrap_or_else(|e| panic!("FRINK_CORS_ORIGINS: {e}"));
        tracing::info!(
            "CORS enabled: {} allow-listed origin(s) ({})",
            origins.len(),
            spec
        );
        let cors = tower_http::cors::CorsLayer::new()
            .allow_origin(tower_http::cors::AllowOrigin::list(origins))
            .allow_methods([axum::http::Method::GET, axum::http::Method::POST])
            .allow_headers([
                axum::http::header::CONTENT_TYPE,
                axum::http::header::AUTHORIZATION,
                // The self-declared client label the monitor records
                // (see `attribution`). A custom header makes every
                // cross-origin call preflighted, so omitting it here
                // would not merely drop the label -- it would fail the
                // request outright.
                axum::http::HeaderName::from_static(attribution::CLIENT_HEADER),
                // Set by hand rather than by `EventSource`, because
                // this API needs POST and a bearer token. Same
                // consequence if it is missing.
                axum::http::HeaderName::from_static("last-event-id"),
                axum::http::HeaderName::from_static(frink_api::agents::AGENT_SECRET_HEADER),
            ]);
        protected = protected.route_layer(cors);
    }

    // Outermost on purpose: every 503 this server can emit -- from a
    // handler, from `require_active`, or from the batch scheduler's
    // queue cap -- leaves with a `Retry-After` a client can act on.
    let watchers = Arc::clone(&state.expert_watchers);
    let app = public
        .merge(protected)
        .layer(axum::middleware::from_fn(limits::retry_after))
        .with_state(state);

    // TLS is off by default -- set FRINK_TLS_CERT and FRINK_TLS_KEY
    // together to serve HTTPS instead of plain HTTP; unset (either or
    // both) preserves the original plain-HTTP behavior exactly. See
    // `security::tls_paths_from_env`'s doc comment for why this can't
    // be meaningfully unit-tested here.
    let tls_paths = security::tls_paths_from_env().unwrap_or_else(|e| panic!("{e}"));
    install_ring_crypto_provider();
    // Both arms bind first and read the address back off the socket
    // rather than trusting the requested one: with `--port 0` the
    // requested port is a lie by construction, and the ready line has
    // to carry what the kernel actually handed out.
    match tls_paths {
        Some(paths) => {
            let config =
                axum_server::tls_rustls::RustlsConfig::from_pem_file(&paths.cert, &paths.key)
                    .await
                    .map_err(|e| {
                        anyhow::anyhow!(
                            "failed to load TLS cert/key ({:?}, {:?}): {e}",
                            paths.cert,
                            paths.key
                        )
                    })?;
            let socket_addr: std::net::SocketAddr = addr
                .parse()
                .map_err(|e| anyhow::anyhow!("invalid FRINK_ADDR {addr:?} for TLS: {e}"))?;
            let listener = std::net::TcpListener::bind(socket_addr)?;
            // Tokio panics outright when handed a BLOCKING socket
            // ("Registering a blocking socket with the tokio runtime is
            // unsupported"), and axum-server registers this one
            // internally. Without this the TLS arm binds, prints its
            // ready line, and then panics on the first accept -- so the
            // failure looks like a healthy start followed by a server
            // that answers nothing.
            listener.set_nonblocking(true)?;
            let bound = listener.local_addr()?;
            tracing::info!("TLS enabled: frink-server listening on https://{bound}");
            // The human-facing line, in `llama serve`'s shape. The JSON
            // on stdout below is the parsed contract and is untouched.
            crate::srvlog::srv("model loaded");
            crate::srvlog::srv(&format!("listening on https://{bound}"));
            announce_ready(bound, "https");

            let handle = axum_server::Handle::new();
            let shutdown_handle = handle.clone();
            tokio::spawn(async move {
                shutdown_signal(exit_on_stdin_close).await;
                watchers.close();
                shutdown_handle.graceful_shutdown(Some(Duration::from_secs(5)));
            });
            axum_server::from_tcp_rustls(listener, config)?
                .handle(handle)
                .serve(app.into_make_service())
                .await?;
        }
        None => {
            let listener = tokio::net::TcpListener::bind(&addr).await?;
            let bound = listener.local_addr()?;
            tracing::info!("frink-server listening on {bound}");
            crate::srvlog::srv("model loaded");
            crate::srvlog::srv(&format!("listening on http://{bound}"));
            announce_ready(bound, "http");
            if let Some(agents) = &agents {
                agents.listen(bound);
            }
            axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    shutdown_signal(exit_on_stdin_close).await;
                    // It waits for open answers, and these have no end of
                    // their own.
                    watchers.close();
                    if let Some(agents) = agents {
                        agents.close().await;
                    }
                })
                .await?;
        }
    }
    Ok(())
}
