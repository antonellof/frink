//! `frink-server`'s argument surface: the llama.cpp-shaped command line
//! both front ends parse, and the environment it lowers to.
//!
//! Split out of `lib.rs` under this repo's "a new file beats a new
//! section" rule, with no behaviour change: the struct, the
//! multi-character short-option rewrite (`-ngl`, `-np`, `-hf`), the
//! device/GPU-layer value types and `apply_cli_overrides` all moved
//! verbatim, along with the tests that cover them.
//!
//! One rule this module holds to, because the repo has already paid for
//! breaking it: **a flag that is accepted must reach the thing it
//! names.** `frink bench --n-gpu-layers 0` was documented as forcing
//! CPU and did not, because the backend was decided before the flag was
//! read. Every override here runs in `apply_cli_overrides`, *before*
//! the runtime and the model loader read the environment.

use frink_core::load_mode::{LoadMode, LOAD_MODE_ENV};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;

use clap::{CommandFactory, FromArgMatches, Parser};
use frink_models::gpu_layers::GpuLayers;

mod sampling;

// `PartialEq` so frink-cli's serve tests can assert that both front
// ends parse a command line into the SAME arguments, rather than
// asserting field by field and missing whichever one is added next.
#[derive(Parser, Debug, PartialEq)]
// `version` with an explicit `display_name`. This struct is both
// `frink-server`'s own argv and the body of frink-cli's `serve`
// subcommand, and clap names an embedded subcommand after its variant:
// `frink serve --version` once printed `frink-serve 0.10.0`, naming a
// binary nobody ships. Both spellings print `frink-server` now, the
// binary this is, at the one workspace version. llama-server takes
// `--version`, so going without it was a gap (ADR 0005).
#[command(
    name = "frink-server",
    display_name = "frink-server",
    version,
    about = "OpenAI-compatible Frink inference server"
)]
pub struct ServerArgs {
    /// Model path (GGUF file or Kimi checkpoint directory).
    #[arg(short = 'm', long = "model", value_name = "FILE")]
    model: Option<String>,

    /// Hugging Face repo to serve, `user/repo[:QUANT]`, llama.cpp's
    /// `-hf`.
    ///
    /// Downloads into the frink cache on first use and reuses it
    /// after, so `-hf TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF:Q4_K_M`
    /// is the whole command. The tag after the colon is a QUANT LABEL,
    /// not a git revision, and it matches without regard to case.
    #[arg(
        long = "hf-repo",
        visible_aliases = ["hf", "hfr"],
        value_name = "REPO[:QUANT]",
        conflicts_with = "model"
    )]
    hf_repo: Option<String>,

    /// Exact filename inside `--hf-repo`, llama.cpp's `-hff`.
    ///
    /// For a repo whose quant labels do not disambiguate, or a file
    /// whose name carries no quant at all.
    #[arg(
        long = "hf-file",
        visible_alias = "hff",
        value_name = "FILE",
        requires = "hf_repo"
    )]
    hf_file: Option<String>,

    /// llama.cpp's `--offline`: forces use of the cache and prevents
    /// network access. A `-hf` reference resolves against the files the
    /// frink cache already holds, and one it does not hold is refused
    /// naming the cache directory.
    #[arg(long, default_value_t = false)]
    offline: bool,

    /// Context size, llama.cpp's `-c`. Sets `FRINK_CB_MAX_CONTEXT`.
    ///
    /// Unset means the ceiling is derived at load from the weights and
    /// the per-token KV against the device budget, capped at the
    /// model's trained context, which is usually what you want.
    #[arg(short = 'c', long = "ctx-size", value_name = "N")]
    ctx_size: Option<usize>,

    /// Require `Authorization: Bearer <key>`, llama.cpp's `--api-key`.
    /// Several keys are a comma-separated list, and the flag repeats.
    /// Sets `FRINK_API_KEY`, which also gates `/admin`.
    #[arg(long = "api-key", value_name = "KEY")]
    api_key: Vec<String>,

    /// Read API keys from a file, one per line, `#` lines skipped:
    /// llama.cpp's `--api-key-file`. Adds to `--api-key`.
    ///
    /// Preferred over `--api-key` on a shared host: an argument is
    /// visible in `ps` to every user on the machine.
    #[arg(long = "api-key-file", value_name = "PATH")]
    api_key_file: Vec<std::path::PathBuf>,

    /// The highest request `priority` each API key may ask for: one
    /// entry per key, in the keys' order (`--api-key` first, then the
    /// files), an empty entry for no limit. A request above its key's
    /// limit is a 400. Sets `FRINK_API_KEY_MAX_PRIORITY`.
    #[arg(
        long = "api-key-max-priority",
        value_name = "N,N,...",
        allow_hyphen_values = true
    )]
    api_key_max_priority: Option<String>,

    /// Name this model answers to in `/v1/models` and in responses,
    /// llama.cpp's `-a` / `--alias`. Sets `FRINK_MODEL_NAME`.
    ///
    /// ONE name: llama.cpp takes a comma-separated list, and a list is
    /// refused here rather than served as one name with commas in it.
    #[arg(
        short = 'a',
        long = "alias",
        visible_alias = "model-alias",
        value_name = "NAME"
    )]
    alias: Option<String>,

    /// The multimodal projector for `-m`, llama.cpp's `-mm` /
    /// `--mmproj`: an `image_url` part on the chat routes (and Responses'
    /// `input_image`, Messages' `image`) and `/completion`'s
    /// `multimodal_data` are decoded through it. Sets
    /// `FRINK_MMPROJ_PATH`. CPU and Metal builds until the rest of the
    /// GPU step of docs/plans/multimodal.md, and refused at startup
    /// beside continuous batching, the KV pool, the paged store and a
    /// draft.
    #[arg(long = "mmproj", visible_alias = "mm", value_name = "FILE")]
    mmproj: Option<String>,

    /// Run the projector's encoder on the GPU, llama.cpp's
    /// `--mmproj-offload` (`LLAMA_ARG_MMPROJ_OFFLOAD`, the default). On
    /// a Metal build it runs on Metal unless `-dev cpu` / `-dev none`
    /// keeps it on the host; `-ngl` does not move it, as upstream.
    #[arg(long = "mmproj-offload", overrides_with = "no_mmproj_offload")]
    mmproj_offload: bool,

    /// Run the projector's encoder on the CPU, llama.cpp's
    /// `--no-mmproj-offload`.
    #[arg(long = "no-mmproj-offload", overrides_with = "mmproj_offload")]
    no_mmproj_offload: bool,

    /// The directory a `file://` image URL is read from, llama.cpp's
    /// `--media-path`. Unset, a `file://` URL is refused. Sets
    /// `FRINK_MEDIA_PATH`.
    #[arg(long = "media-path", value_name = "PATH")]
    media_path: Option<std::path::PathBuf>,

    /// KV cache type for K, llama.cpp's `--cache-type-k`, K only as
    /// upstream (V is `--ctv`): `f16` (the default) or `f32` on every
    /// host store, `q8_0` on the CPU's (#535) and Metal's device store,
    /// `q4_0` on Metal's only. CUDA's host store is f32.
    ///
    /// Validated against the same vocabulary `frink run` uses
    /// (`frink_models::ctk`): the two flags set the same variable, and
    /// an engine that refuses a value on one binary while silently
    /// serving f16 on the other is two answers to one question.
    #[arg(
        long = "ctk",
        visible_alias = "cache-type-k",
        value_name = "TYPE",
        value_parser = frink_models::ctk::parse_value
    )]
    ctk: Option<String>,

    /// KV cache type for V, llama.cpp's `--cache-type-v`, under `--ctk`'s
    /// vocabulary and f16 by default. Sets `FRINK_CTV`. The CPU store
    /// keeps any pair of f32, f16 and q8_0; Metal's keeps one type for K
    /// and V and refuses a pair that differs, at startup.
    #[arg(
        long = "ctv",
        visible_alias = "cache-type-v",
        value_name = "TYPE",
        value_parser = frink_models::ctk::parse_value
    )]
    ctv: Option<String>,

    /// Accepted and already the default: frink always compiles and
    /// evaluates the GGUF's own `tokenizer.chat_template`. llama.cpp
    /// needs `--jinja` to do that, so a command copied from there
    /// carries it, and dying on an unknown flag would be a worse answer
    /// than saying "yes, always".
    #[arg(long = "jinja", default_value_t = false)]
    jinja: bool,

    /// Refused rather than ignored: frink has no
    /// template-free/sniffing mode to fall back to. See `--jinja`.
    #[arg(long = "no-jinja", default_value_t = false)]
    no_jinja: bool,

    /// A chat template in place of the GGUF's own, llama.cpp's
    /// `--chat-template`: its Jinja source, or `chatml`. Any other bare
    /// name is refused. Sets `FRINK_CHAT_TEMPLATE`.
    #[arg(
        long = "chat-template",
        value_name = "JINJA_TEMPLATE",
        overrides_with = "chat_template_file"
    )]
    chat_template: Option<String>,

    /// `--chat-template`, read from a file. The later of the two wins,
    /// as in llama.cpp.
    #[arg(
        long = "chat-template-file",
        value_name = "JINJA_TEMPLATE_FILE",
        overrides_with = "chat_template"
    )]
    chat_template_file: Option<std::path::PathBuf>,

    /// Template variables for every request, as a JSON object,
    /// llama.cpp's `--chat-template-kwargs`. Repeatable. A request's own
    /// `chat_template_kwargs` win. Sets `FRINK_CHAT_TEMPLATE_KWARGS`.
    #[arg(long = "chat-template-kwargs", value_name = "STRING")]
    chat_template_kwargs: Vec<String>,

    /// Thinking in the chat, llama.cpp's `-rea`: `on`, `off` or `auto`
    /// (the default), which turns it on where the template supports it.
    /// `on` and `off` set the `enable_thinking` template variable for
    /// every request.
    #[arg(
        long = "reasoning",
        visible_alias = "rea",
        value_name = "on|off|auto",
        allow_hyphen_values = true
    )]
    reasoning: Option<String>,

    /// The `reasoning_effort` template variable for every request,
    /// llama.cpp's `--reasoning-effort`, passed to the template as given.
    /// `default` leaves the template's own. Refused beside a
    /// `--chat-template-kwargs` that sets `reasoning_effort` to another
    /// value.
    #[arg(long = "reasoning-effort", value_name = "LEVEL")]
    reasoning_effort: Option<String>,

    /// Keep every earlier turn's reasoning in the prompt, llama.cpp's
    /// `--reasoning-preserve` and its default: the `preserve_reasoning`
    /// template variable, which a template that can drop old thoughts
    /// reads. A request's own `chat_template_kwargs` win.
    #[arg(long = "reasoning-preserve", overrides_with = "no_reasoning_preserve")]
    reasoning_preserve: bool,

    /// Let such a template drop earlier turns' reasoning
    /// (`preserve_reasoning` false). The later of the pair wins.
    #[arg(long = "no-reasoning-preserve", overrides_with = "reasoning_preserve")]
    no_reasoning_preserve: bool,

    /// Accepted; frink does no warm-up pass, so there is none to skip.
    #[arg(long = "no-warmup", default_value_t = false)]
    no_warmup: bool,

    /// Flash attention: `auto` (the default), `on` or `off`. `off` runs
    /// on the CPU over an f32 cache (`-ctk f32 -ctv f32`) and is refused
    /// elsewhere.
    #[arg(long = "flash-attn", visible_alias = "fa", value_name = "MODE", num_args = 0..=1, default_missing_value = "auto")]
    flash_attn: Option<String>,

    /// How weights are held, llama.cpp's `-lm`: `auto` (the default) or
    /// `mmap` keep them mapped from the file, `none` reads them into
    /// memory of their own, and `mmap+mlock` and `mlock` do the same and
    /// lock them in RAM. `dio` is refused.
    #[arg(long = "load-mode", visible_alias = "lm", value_name = "MODE", value_parser = LoadMode::parse)]
    load_mode: Option<LoadMode>,

    /// Hugging Face access token for `-hf`, llama.cpp's `-hft` /
    /// `--hf-token`. Sets `HF_TOKEN`, the variable the downloader
    /// already reads and the one llama.cpp declares on this flag.
    #[arg(long = "hf-token", visible_alias = "hft", value_name = "TOKEN")]
    hf_token: Option<String>,

    /// PEM private key to serve HTTPS with, llama.cpp's
    /// `--ssl-key-file`. Sets `FRINK_TLS_KEY`; needs `--ssl-cert-file`.
    #[arg(long = "ssl-key-file", value_name = "FNAME")]
    ssl_key_file: Option<PathBuf>,

    /// PEM certificate to serve HTTPS with, llama.cpp's
    /// `--ssl-cert-file`. Sets `FRINK_TLS_CERT`; needs `--ssl-key-file`.
    #[arg(long = "ssl-cert-file", value_name = "FNAME")]
    ssl_cert_file: Option<PathBuf>,

    /// Comma-separated origins allowed by CORS, llama.cpp's
    /// `--cors-origins`. Sets `FRINK_CORS_ORIGINS`.
    ///
    /// Exact origins only. llama.cpp's default `*` and its special value
    /// `localhost` (reflect the Origin header when it is local) are
    /// refused by name: frink has no wildcard by design, and `localhost`
    /// would otherwise be taken as the literal origin `localhost`, which
    /// no browser sends.
    #[arg(long = "cors-origins", value_name = "ORIGINS")]
    cors_origins: Option<String>,

    /// Threads that process HTTP requests, llama.cpp's
    /// `--threads-http`. Sets `FRINK_TOKIO_WORKERS`. A count below 1
    /// (llama.cpp's default is `-1`) keeps frink's own default, as it
    /// keeps llama.cpp's; generation does not run on these threads in
    /// either engine.
    #[arg(long = "threads-http", value_name = "N", allow_hyphen_values = true)]
    threads_http: Option<i64>,

    /// Accepted: `/metrics` (Prometheus text format) is always served,
    /// so llama.cpp's switch to turn it on has nothing left to turn on.
    #[arg(long = "metrics", default_value_t = false)]
    metrics: bool,

    /// Serve `GET /slots`, llama.cpp's `--slots` and its default. Sets
    /// `FRINK_ENDPOINT_SLOTS`.
    #[arg(long = "slots", overrides_with = "no_slots")]
    slots: bool,

    /// Refuse `GET /slots` as llama.cpp does without it. The later of the
    /// pair wins.
    #[arg(long = "no-slots", overrides_with = "slots")]
    no_slots: bool,

    /// Assemble `/infill` prompts Suffix/Prefix/Middle rather than
    /// Prefix/Suffix/Middle, llama.cpp's `--spm-infill`. Sets
    /// `FRINK_SPM_INFILL`.
    #[arg(long = "spm-infill", default_value_t = false)]
    spm_infill: bool,

    /// IP address to listen on.
    #[arg(long, value_name = "HOST")]
    host: Option<IpAddr>,

    /// Port to listen on. `0` asks the kernel for a free one; the
    /// actually-bound address is then announced on stdout (see
    /// [`announce_ready`]), which is how a supervising process is meant
    /// to learn it.
    #[arg(long, value_name = "PORT")]
    port: Option<u16>,

    /// CPU threads (sets FRINK_CPU_THREADS and RAYON_NUM_THREADS).
    #[arg(short = 't', long = "threads", value_name = "N")]
    threads: Option<usize>,

    /// Device used for offloading (`none` disables GPU use).
    #[arg(
        long = "device",
        visible_alias = "dev",
        value_name = "DEVICE",
        ignore_case = true,
        value_parser = clap::builder::TypedValueParser::map(
            clap::builder::PossibleValuesParser::new(OffloadDevice::ALL.map(|d| d.as_str())),
            |s| s.parse::<OffloadDevice>().expect("a listed value parses"),
        ),
    )]
    device: Option<OffloadDevice>,

    /// Print available offload devices and exit.
    #[arg(long = "list-devices", default_value_t = false)]
    pub(crate) list_devices: bool,

    /// GPU layers: `0`, `auto`, `all`, or a count at or above the
    /// model's layer count.
    ///
    /// Partial placement is not implemented, so a PARTIAL count is
    /// refused at startup against the model's own layer count, as
    /// `frink run` refuses it. This used to say "any value above zero
    /// enables all supported operations", which is `-ngl 10` silently
    /// offloading every layer of a model the user was trying to fit.
    #[arg(
        long = "n-gpu-layers",
        visible_aliases = ["gpu-layers", "ngl"],
        value_name = "N"
    )]
    n_gpu_layers: Option<GpuLayers>,

    /// MCP tool-server config JSON (stub: listed in `/v1/models` metadata).
    #[arg(long = "mcp-config", value_name = "PATH")]
    pub(crate) mcp_config: Option<PathBuf>,

    /// Exit when stdin reaches EOF (for a supervising parent process).
    ///
    /// Opt-in on purpose: a server started with stdin redirected from
    /// `/dev/null` -- systemd, cron, `nohup` -- sees EOF immediately,
    /// and making this the default would turn those into a server that
    /// exits the moment it starts. A parent that *wants* the guarantee
    /// (the desktop shell) passes the flag and keeps the pipe open.
    #[arg(long = "exit-on-stdin-close", default_value_t = false)]
    pub(crate) exit_on_stdin_close: bool,

    /// Share one batched decode worker across concurrent requests
    /// (llama.cpp `-cb`). Also sets `FRINK_CONTINUOUS_BATCHING=1`.
    #[arg(
        long = "cont-batching",
        visible_aliases = ["continuous-batching", "cb"],
        default_value_t = false
    )]
    cont_batching: bool,

    /// Keep the private decode loop, even with `--parallel`
    /// (`FRINK_CONTINUOUS_BATCHING=0`). Continuous batching is off
    /// unless `--cont-batching` or `--parallel` asks for it.
    #[arg(
        long = "no-cont-batching",
        visible_alias = "nocb",
        default_value_t = false,
        conflicts_with = "cont_batching"
    )]
    no_cont_batching: bool,

    /// Max concurrent sequences under continuous batching (llama.cpp
    /// `-np`). Sets `FRINK_CB_MAX_SEQS`; implies `--cont-batching`
    /// unless `--no-cont-batching` is set.
    #[arg(long = "parallel", visible_alias = "np", value_name = "N")]
    parallel: Option<usize>,

    /// Logical maximum prompt tokens per forward pass, llama.cpp's
    /// `-b`. See [`crate::prefill_batch`] for how it and `-ub` resolve
    /// to the one number frink keeps.
    #[arg(long = "batch-size", visible_alias = "b", value_name = "N")]
    batch_size: Option<usize>,

    /// Physical maximum prompt tokens per forward pass, llama.cpp's
    /// `-ub`. Clamped to `--batch-size` when both are given.
    #[arg(long = "ubatch-size", visible_alias = "ub", value_name = "N")]
    ubatch_size: Option<usize>,

    /// A smaller checkpoint of the same family and tokenizer that drafts
    /// for speculative decoding, llama.cpp's `-md`. Sets
    /// `FRINK_MODEL_DRAFT`. The output is the output without it; see
    /// `crate::server_draft` for where it runs and where it refuses.
    #[arg(
        long = "model-draft",
        visible_aliases = ["md", "spec-draft-model"],
        value_name = "GGUF"
    )]
    model_draft: Option<String>,

    /// Tokens the drafter proposes per verification step, llama.cpp's
    /// `--draft-max`. Sets `FRINK_DRAFT_MAX`.
    #[arg(
        long = "draft-max",
        visible_aliases = ["draft", "draft-n"],
        value_name = "N"
    )]
    draft_max: Option<usize>,

    /// The drafter stops a block at a token whose own probability is
    /// below this, llama.cpp's `--draft-p-min`. Sets `FRINK_DRAFT_P_MIN`.
    #[arg(
        long = "draft-p-min",
        visible_alias = "spec-draft-p-min",
        value_name = "P"
    )]
    draft_p_min: Option<f32>,

    /// `--spec-type` and `--spec-ngram-*`. Set `FRINK_SPEC_TYPE` and
    /// `FRINK_SPEC_NGRAM`.
    #[command(flatten)]
    spec: frink_core::argv::spec::SpecArgs,

    /// Directory slot files are saved into and restored from,
    /// llama.cpp's `--slot-save-path`. Sets `FRINK_SLOT_SAVE_PATH`.
    ///
    /// `POST /slots/{id_slot}?action=save|restore` refuses with a 501
    /// naming this flag while it is unset, exactly as llama.cpp does
    /// (`tools/server/server-context.cpp:4538`): a server that would
    /// write KV state to disk should have been told where.
    #[arg(long = "slot-save-path", value_name = "DIR")]
    slot_save_path: Option<PathBuf>,

    /// LoRA adapter GGUF (llama.cpp's `--lora`), applied at scale 1.
    /// Repeatable; comma-separated values are accepted as upstream
    /// accepts them. Sets `FRINK_LORA` together with `--lora-scaled`,
    /// and every load -- the first and each `/admin/models/load` --
    /// attaches the same adapters or refuses the checkpoint by name.
    #[arg(long = "lora", value_name = "FILE", action = clap::ArgAction::Append)]
    lora: Vec<String>,

    /// LoRA adapter with a scale, `FILE:SCALE` (llama.cpp's
    /// `--lora-scaled`). Repeatable; adapters are numbered in the order
    /// given, every `--lora` before every `--lora-scaled`, and that
    /// number is the `id` `POST /lora-adapters` and a request's `lora`
    /// field address.
    #[arg(long = "lora-scaled", value_name = "FILE:SCALE", action = clap::ArgAction::Append)]
    lora_scaled: Vec<String>,

    /// Load the adapters but apply none of them until a
    /// `POST /lora-adapters` sets their scales (llama.cpp's
    /// `--lora-init-without-apply`). Sets `FRINK_LORA_INIT_WITHOUT_APPLY`.
    #[arg(long = "lora-init-without-apply", default_value_t = false)]
    lora_init_without_apply: bool,

    /// Start even though another frink process is already holding a
    /// model. Off by default: two models on one box do not share it,
    /// they thrash it, and both serve slower than either would alone.
    /// `FRINK_ALLOW_MULTIPLE_INSTANCES=1` does the same.
    #[arg(long = "allow-multiple-instances", default_value_t = false)]
    pub(crate) allow_multiple_instances: bool,

    /// Token budget for thinking, llama.cpp's `--reasoning-budget`: -1
    /// for unrestricted, 0 for immediate end, N>0 for a token budget
    /// (default: -1). The server default a request's
    /// `reasoning_budget_tokens` falls back to when it is absent or -1;
    /// sets `FRINK_REASONING_BUDGET`. Enforced in the sampler: once N
    /// tokens of thought have followed the opener, the closer is forced
    /// so the answer still arrives.
    #[arg(
        long = "reasoning-budget",
        value_name = "N",
        allow_hyphen_values = true
    )]
    reasoning_budget: Option<i64>,

    /// Continue a trailing assistant message instead of starting a new
    /// turn, llama.cpp's `--prefill-assistant` (the default). A request
    /// can still say `continue_final_message: false`.
    #[arg(long = "prefill-assistant", default_value_t = false)]
    prefill_assistant: bool,

    /// Treat a trailing assistant message as a complete turn,
    /// llama.cpp's `--no-prefill-assistant`. Sets
    /// `FRINK_PREFILL_ASSISTANT=0`; a request's own
    /// `continue_final_message` still wins.
    #[arg(
        long = "no-prefill-assistant",
        default_value_t = false,
        conflicts_with = "prefill_assistant"
    )]
    no_prefill_assistant: bool,

    /// Whether a request that disables its tools or names one tells the
    /// model so at the end of the last user message, llama.cpp's
    /// `--prompt-hints` (default on). A request's `prompt_hints` wins.
    #[arg(
        long = "prompt-hints",
        value_name = "on|off",
        value_parser = crate::prompt_hint::parse
    )]
    pub(crate) prompt_hints: Option<bool>,

    /// llama-server's sampling flags, as the defaults a request's absent
    /// fields resolve to. Lowered to `FRINK_SAMPLING_DEFAULTS`.
    #[command(flatten)]
    pub(crate) sampling: sampling::SamplingFlags,
}

impl ServerArgs {
    /// Parses `frink-server`'s own argv, including the llama.cpp-style
    /// multi-character short options (`-ngl`, `-dev`) that clap cannot
    /// express and which are rewritten to their long forms first.
    ///
    /// Public because frink-cli's `serve` subcommand hands the same
    /// arguments to the same parser rather than reimplementing it.
    pub fn parse_llama_style<I>(argv: I) -> Self
    where
        I: IntoIterator<Item = String>,
    {
        let mut cmd = Self::built_command();
        let argv = llama_style_argv(&cmd, argv.into_iter().collect(), |k| std::env::var(k).ok())
            .unwrap_or_else(|e| cmd.error(clap::error::ErrorKind::UnknownArgument, e).exit());
        let matches = cmd
            .try_get_matches_from_mut(argv)
            .unwrap_or_else(|e| e.exit());
        Self::from_arg_matches(&matches).unwrap_or_else(|e| e.exit())
    }

    /// The command [`Self::parse_llama_style`] parses with, built, with
    /// llama.cpp's `--usage` spelling of help added before clap indexes
    /// the spellings ([`frink_core::argv::with_usage_alias`]).
    pub fn built_command() -> clap::Command {
        let mut cmd = frink_core::argv::with_usage_alias(Self::command());
        cmd.build();
        cmd
    }
}

use frink_models::offload::OffloadDevice;

/// Whether this build of the server has the Metal kernels compiled in.
///
/// Exists for the front ends that link this library: frink-cli's
/// `metal` feature has to forward into frink-server
/// (`frink-server?/metal`) or `frink serve --device metal` refuses on
/// a Metal host while `frink run` on the same binary uses it. That
/// mismatch is one Cargo manifest edit away and compiles cleanly, so
/// frink-cli asserts on this constant at compile time.
pub const BUILT_WITH_METAL: bool = cfg!(feature = "metal");

/// Whether this build of the server has the CUDA kernels compiled in.
/// See [`BUILT_WITH_METAL`].
pub const BUILT_WITH_CUDA: bool = cfg!(any(feature = "cuda", feature = "rocm"));

/// `argv` as clap should see it: llama.cpp's single-dash names
/// rewritten from the command's own spellings ([`frink_core::argv`]),
/// then every set `LLAMA_ARG_*` variable appended as its flag
/// ([`crate::llama_env`]). `cmd` must be built.
fn llama_style_argv(
    cmd: &clap::Command,
    argv: Vec<String>,
    env: impl Fn(&str) -> Option<String>,
) -> Result<Vec<String>, String> {
    let mut argv = argv.into_iter();
    let program = argv.next().unwrap_or_else(|| "frink-server".to_string());
    let tail = frink_core::argv::expand_single_dash_names(cmd, argv.collect())?;
    let tail = crate::llama_env::prepend_llama_arg_env(cmd, tail, env)?;
    Ok(std::iter::once(program).chain(tail).collect())
}

/// The layer count `-ngl` is checked against, read from the GGUF header
/// alone. `None` for a checkpoint directory or an unreadable file.
fn model_layer_count(path: &str) -> Option<usize> {
    let file = frink_gguf::ShardedGguf::open(path).ok()?;
    let arch = file.metadata_str("general.architecture")?;
    file.metadata_u64(&format!("{arch}.block_count"))
        .map(|n| n as usize)
}

/// What `-ngl` and `-dev` asked for, as given on the command line.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct OffloadAsk {
    pub(crate) layers: Option<GpuLayers>,
    pub(crate) device: Option<OffloadDevice>,
    /// `--mmproj-offload` / `--no-mmproj-offload`, `None` for neither
    /// (on, upstream's default).
    pub(crate) mmproj_offload: Option<bool>,
}

impl OffloadAsk {
    /// [`frink_models::offload::asks_for_a_device`] of the two flags.
    pub(crate) fn is_explicit(&self) -> bool {
        frink_models::offload::asks_for_a_device(self.layers, self.device)
    }
}

/// Set once by [`record_offload_ask`], from `run_server` alone: unset
/// (nothing asked) in a process that never parsed a command line, so a
/// test that applies `-ngl 99` cannot change what another test loads.
static OFFLOAD_ASK: std::sync::OnceLock<OffloadAsk> = std::sync::OnceLock::new();

/// Keeps what `-ngl` and `-dev` asked for, for the model loader, which
/// refuses an engine with no device path when a device was asked for:
/// at startup and on every `/admin/models/load` swap.
pub(crate) fn record_offload_ask(args: &ServerArgs) {
    let _ = OFFLOAD_ASK.set(OffloadAsk {
        layers: args.n_gpu_layers,
        device: args.device,
        mmproj_offload: mmproj_offload(args),
    });
}

/// `--mmproj-offload` / `--no-mmproj-offload` (and their variable):
/// `None` when neither was given.
pub(crate) fn mmproj_offload(args: &ServerArgs) -> Option<bool> {
    frink_core::argv::flag_pair(args.mmproj_offload, args.no_mmproj_offload)
}

/// The offload this process was started with, for the model loader.
pub(crate) fn offload_ask() -> OffloadAsk {
    OFFLOAD_ASK.get().copied().unwrap_or_default()
}

/// Refuses `-ngl`/`-dev` asking for a device `arch`'s engine has no
/// path on, as `frink run` does. The device path of the engines of
/// [`frink_models::metal_only_engine_issue`] is Metal's: with `metal_build`, `-ngl all` (or `-dev metal`) runs
/// it there; without, an explicit offload is refused, and `-dev` naming
/// CUDA, ROCm or Vulkan is refused on every build. The engines of
/// [`frink_models::is_host_only_arch`] have no device path at all (#538),
/// so any explicit ask is refused on every build. Serving every layer on
/// the host after the operator asked for a GPU would be a flag accepted
/// and not honoured (ADR 0005). Without an explicit ask (no `-ngl`, or
/// `-ngl 0`) nothing is refused.
pub(crate) fn refuse_offload_the_engine_cannot_do(
    arch: &str,
    ask: OffloadAsk,
    metal_build: bool,
) -> anyhow::Result<()> {
    let OffloadAsk { layers, device, .. } = ask;
    let offload = layers.is_none_or(GpuLayers::offload_enabled);
    let explicit_layers = matches!(layers, Some(GpuLayers::All))
        || matches!(layers, Some(GpuLayers::Count(n)) if n > 0);
    if frink_models::is_host_only_arch(arch) {
        let names_a_device = offload && device.is_some_and(|d| d != OffloadDevice::Cpu);
        if explicit_layers || names_a_device {
            anyhow::bail!(
                "--n-gpu-layers / --device: the {arch} engine runs on the host CPU only (no \
                 Metal, CUDA, ROCm or Vulkan path yet, #538); refusing rather than serving every \
                 layer on the host. Pass -ngl 0"
            );
        }
        return Ok(());
    }
    let Some(issue) = frink_models::metal_only_engine_issue(arch) else {
        return Ok(());
    };
    if offload
        && matches!(
            device,
            Some(OffloadDevice::Cuda | OffloadDevice::Rocm | OffloadDevice::Vulkan)
        )
    {
        anyhow::bail!(
            "--device {}: the {arch} engine's device path is Metal only (no CUDA, ROCm or \
             Vulkan path yet, {issue}); refusing rather than serving every layer on the host. \
             Pass -ngl 0{}",
            device.map(OffloadDevice::as_str).unwrap_or_default(),
            if metal_build { " or -dev metal" } else { "" }
        );
    }
    let explicit_metal = offload && device == Some(OffloadDevice::Metal);
    if !metal_build && (explicit_layers || explicit_metal) {
        anyhow::bail!(
            "--n-gpu-layers / --device: the {arch} engine's device path is Metal only (no \
             CUDA or Vulkan path yet, {issue}), and this build has no Metal; refusing rather than \
             serving every layer on the host. Pass -ngl 0, or build with --features metal"
        );
    }
    Ok(())
}

fn cli_bind_addr(args: &ServerArgs, env_addr: Option<&str>) -> Option<String> {
    if args.host.is_none() && args.port.is_none() {
        return None;
    }

    let existing = env_addr.and_then(|value| value.parse::<SocketAddr>().ok());
    let host = args
        .host
        .or_else(|| existing.map(|addr| addr.ip()))
        .unwrap_or(IpAddr::V4(Ipv4Addr::LOCALHOST));
    let port = args
        .port
        .or_else(|| existing.map(|addr| addr.port()))
        .unwrap_or(8383);
    Some(SocketAddr::new(host, port).to_string())
}

/// Resolves a `-hf` reference to a local path, downloading it once.
///
/// Progress goes to STDERR, not stdout: stdout carries the
/// `frink.server.ready` line a supervising process parses, and a
/// progress bar in the middle of it would break that contract.
fn resolve_hf_repo(spec: &str, file: Option<&str>, offline: bool) -> anyhow::Result<String> {
    let mut hf = frink_models::hub::HfRef::parse(spec);
    if let Some(f) = file {
        hf.file = Some(f.to_string());
    }
    eprintln!(
        "frink: resolving {} {}{}",
        hf.repo,
        if offline {
            "in the cache"
        } else {
            "on the Hub"
        },
        hf.quant
            .as_deref()
            .map(|q| format!(" ({q})"))
            .unwrap_or_default()
    );

    let mut last = std::time::Instant::now();
    let mut draw = move |done: u64, total: Option<u64>| {
        if last.elapsed() < std::time::Duration::from_millis(200) {
            return;
        }
        last = std::time::Instant::now();
        let mib = done as f64 / 1024.0 / 1024.0;
        match total {
            Some(t) if t > 0 => {
                eprint!(
                    "\r  {mib:>9.1} MiB  {:5.1}%",
                    (done as f64 / t as f64) * 100.0
                )
            }
            _ => eprint!("\r  {mib:>9.1} MiB"),
        }
    };

    let (path, downloaded) = hf
        .ensure_local_with(offline, &mut draw)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    if downloaded {
        eprintln!();
        eprintln!("frink: downloaded {}", path.display());
    } else {
        eprintln!("frink: using cached {}", path.display());
    }
    Ok(path.to_string_lossy().into_owned())
}

/// `--cors-origins` values llama.cpp gives a meaning frink does not
/// have, refused by name before `FRINK_CORS_ORIGINS` would read them as
/// something else (`security::parse_cors_origins` refuses `*` too, but
/// only once the router is built, after the model has loaded).
fn check_cors_origins(spec: &str) -> anyhow::Result<()> {
    for origin in spec.split(',').map(str::trim) {
        match origin {
            "*" => anyhow::bail!(
                "--cors-origins *: frink allows exact origins only, by design. List the \
                 origins to allow"
            ),
            "localhost" => anyhow::bail!(
                "--cors-origins localhost: llama.cpp's special value (reflect the Origin header \
                 when it is local) is not implemented. List the exact origins, e.g. \
                 http://localhost:5173"
            ),
            _ => {}
        }
    }
    Ok(())
}

/// `FRINK_CHAT_TEMPLATE_KWARGS` as the flags set it, or `None` when no
/// flag wrote a kwarg. llama.cpp's defaults alone are put back by every
/// load, and writing them would replace a value set in the environment.
fn kwargs_env_value(flags: &frink_models::template_flags::TemplateFlags) -> Option<String> {
    flags
        .kwargs_given
        .then(|| serde_json::Value::Object(flags.kwargs.clone()).to_string())
}

/// What the chat-template flags mean, checked before a model loads.
pub(crate) fn template_flags(
    args: &ServerArgs,
) -> anyhow::Result<frink_models::template_flags::TemplateFlags> {
    let reasoning = args
        .reasoning
        .as_deref()
        .map(frink_core::argv::reasoning_switch)
        .transpose()
        .map_err(anyhow::Error::msg)?
        .flatten();
    frink_models::template_flags::TemplateFlags::resolve(
        frink_models::template_flags::TemplateFlagValues {
            template: args.chat_template.as_deref(),
            template_file: args.chat_template_file.as_deref(),
            kwargs: &args.chat_template_kwargs,
            reasoning,
            reasoning_effort: args.reasoning_effort.as_deref(),
            reasoning_preserve: frink_core::argv::flag_pair(
                args.reasoning_preserve,
                args.no_reasoning_preserve,
            ),
        },
    )
    .map_err(anyhow::Error::msg)
}

pub(crate) fn apply_cli_overrides(args: &ServerArgs) -> anyhow::Result<()> {
    if let Some(token) = &args.hf_token {
        // Before `-hf` is resolved below, which is what reads it.
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var("HF_TOKEN", token) };
    }
    if let Some(model) = &args.model {
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var("FRINK_MODEL_PATH", model) };
    }
    if let Some(spec) = &args.hf_repo {
        let path = resolve_hf_repo(spec, args.hf_file.as_deref(), args.offline)?;
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var("FRINK_MODEL_PATH", &path) };
    }
    if let Some(n) = args.ctx_size {
        if n == 0 {
            anyhow::bail!("--ctx-size must be greater than zero");
        }
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var("FRINK_CB_MAX_CONTEXT", n.to_string()) };
    }
    if let Some(keys) = api_key_row(&args.api_key, &args.api_key_file)? {
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var("FRINK_API_KEY", keys) };
    }
    if let Some(caps) = &args.api_key_max_priority {
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var("FRINK_API_KEY_MAX_PRIORITY", caps) };
    }
    if let Some(alias) = &args.alias {
        if alias.contains(',') {
            anyhow::bail!(
                "--alias {alias}: frink serves one model name, and llama.cpp's comma-separated \
                 list of aliases is not implemented. Pass one name"
            );
        }
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var("FRINK_MODEL_NAME", alias) };
    }
    if let Some(path) = &args.mmproj {
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var(crate::media::MMPROJ_ENV, path) };
    }
    if let Some(dir) = &args.media_path {
        crate::media::check_media_path(dir)?;
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var(crate::media::MEDIA_PATH_ENV, dir) };
    }
    if let Some(ctk) = &args.ctk {
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var("FRINK_CTK", ctk.trim()) };
    }
    if let Some(ctv) = &args.ctv {
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var("FRINK_CTV", ctv.trim()) };
    }
    // Refused by NAME rather than ignored. A prompt framed by a
    // hand-written guess instead of the checkpoint's own template is
    // the kind of wrong answer that reads as a model quality problem,
    // so "frink cannot do that" is the honest reply.
    if args.no_jinja {
        anyhow::bail!(
            "--no-jinja: frink has no template-free mode. It compiles and evaluates the GGUF's \
             own tokenizer.chat_template, which is what llama.cpp's --jinja turns on, and there \
             is no sniffing fallback to switch to. Use --no-cnv on `frink run` for a raw \
             completion"
        );
    }
    if let Some(mode) = args.load_mode {
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var(LOAD_MODE_ENV, mode.name()) };
    }
    if let Some(mode) = &args.flash_attn {
        let mode = frink_core::argv::flash_attn(mode).map_err(|e| anyhow::anyhow!(e))?;
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var(frink_models::FLASH_ATTN_ENV, mode.name()) };
        if args.mmproj.is_some() {
            frink_models::refuse_flash_attn_off("the vision tower (--mmproj)")
                .map_err(|e| anyhow::anyhow!(e))?;
        }
    }
    match (&args.ssl_key_file, &args.ssl_cert_file) {
        (Some(key), Some(cert)) => {
            // SAFETY: called before the runtime starts worker threads.
            unsafe {
                std::env::set_var("FRINK_TLS_KEY", key);
                std::env::set_var("FRINK_TLS_CERT", cert);
            }
        }
        (None, None) => {}
        _ => anyhow::bail!(
            "--ssl-key-file and --ssl-cert-file must be given together: HTTPS needs both the \
             key and the certificate, and serving plain HTTP instead would ignore the one given"
        ),
    }
    if let Some(origins) = &args.cors_origins {
        check_cors_origins(origins)?;
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var("FRINK_CORS_ORIGINS", origins) };
    }
    // llama.cpp reads any count below 1 as "pick the default"
    // (`server-http.cpp`: `if (n_threads_http < 1)`), so `0` and `-1`
    // both keep frink's own default here too.
    if let Some(n) = args.threads_http.filter(|n| *n > 0) {
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var("FRINK_TOKIO_WORKERS", n.to_string()) };
    }

    if let Some(addr) = cli_bind_addr(args, std::env::var("FRINK_ADDR").ok().as_deref()) {
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var("FRINK_ADDR", addr) };
    }

    if let Some(threads) = args.threads {
        if threads == 0 {
            anyhow::bail!("--threads must be greater than zero");
        }
        // SAFETY: called before the runtime starts worker threads.
        unsafe {
            std::env::set_var("FRINK_CPU_THREADS", threads.to_string());
            std::env::set_var("RAYON_NUM_THREADS", threads.to_string());
        }
    }

    if let Some(layers @ GpuLayers::Count(n)) = args.n_gpu_layers {
        if n > 0 {
            let path = std::env::var("FRINK_MODEL_PATH").ok();
            let n_layers = path.as_deref().and_then(model_layer_count).ok_or_else(|| {
                anyhow::anyhow!(
                    "--n-gpu-layers {n}: the model's layer count could not be read, so whether \
                     {n} is all of them cannot be checked, and a partial offload is not \
                     implemented. Use `-ngl all` or `-ngl 0`"
                )
            })?;
            layers.check_supported(n_layers)?;
        }
    }
    if args.device.is_none() && args.n_gpu_layers.is_none() {
        // device overrides skipped
    } else {
        let layers = args.n_gpu_layers.unwrap_or(GpuLayers::Auto);
        let device = OffloadDevice::with_offload(args.device, layers.offload_enabled());
        // SAFETY: called before the runtime starts worker threads.
        unsafe { frink_models::offload::select(device)? };
    }

    if let Some(n) = args.parallel {
        if n == 0 {
            anyhow::bail!("--parallel must be greater than zero");
        }
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var("FRINK_CB_MAX_SEQS", n.to_string()) };
    }

    let lora_specs = frink_models::lora_attach::LoraSpec::from_flags(&args.lora, &args.lora_scaled)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    if !lora_specs.is_empty() {
        for spec in &lora_specs {
            if !spec.path.is_file() {
                anyhow::bail!(
                    "--lora {}: no such file. An adapter that cannot be opened would be \
                     discovered at model load rather than at startup",
                    spec.path.display()
                );
            }
        }
        let value = lora_specs
            .iter()
            .map(|s| format!("{}:{}", s.path.display(), s.scale))
            .collect::<Vec<_>>()
            .join(",");
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var(crate::lora::ENV_SPECS, value) };
    }
    if args.lora_init_without_apply {
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var(crate::lora::ENV_INIT_WITHOUT_APPLY, "1") };
    }

    if let Some(dir) = &args.slot_save_path {
        if !dir.is_dir() {
            anyhow::bail!(
                "--slot-save-path {} is not a directory. Slots are written into it by name, so \
                 a path that does not exist would be discovered on the first save rather than \
                 at startup",
                dir.display()
            );
        }
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var("FRINK_SLOT_SAVE_PATH", dir) };
    }
    if let Some(on) = frink_core::argv::flag_pair(args.slots, args.no_slots) {
        let value = if on { "1" } else { "0" };
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var(crate::slots::listing::ENDPOINT_SLOTS_ENV, value) };
    }
    if args.spm_infill {
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var(crate::completion::infill::SPM_INFILL_ENV, "1") };
    }

    // Lowered to the variables `server_draft::from_env` reads, which
    // also refuses, at load, a deployment that would not draft.
    if let Some(path) = &args.model_draft {
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var(crate::server_draft::DRAFT_ENV, path) };
    }
    if let Some(n) = args.draft_max {
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var(crate::server_draft::DRAFT_MAX_ENV, n.to_string()) };
    }
    if let Some(p) = args.draft_p_min {
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var(crate::server_draft::DRAFT_P_MIN_ENV, p.to_string()) };
    }

    for (name, value) in [
        (crate::server_draft::SPEC_TYPE_ENV, args.spec.types()),
        (crate::server_draft::SPEC_NGRAM_ENV, args.spec.sizes()),
    ] {
        if let Some(value) = value {
            // SAFETY: called before the runtime starts worker threads.
            unsafe { std::env::set_var(name, value) };
        }
    }

    let template_flags = template_flags(args)?;
    if let Some(source) = &template_flags.source {
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var(crate::chat_template::TEMPLATE_ENV, source) };
    }
    if let Some(kwargs) = kwargs_env_value(&template_flags) {
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var(crate::chat_template::TEMPLATE_KWARGS_ENV, kwargs) };
    }

    for (flag, value) in [
        ("--batch-size", args.batch_size),
        ("--ubatch-size", args.ubatch_size),
    ] {
        if value == Some(0) {
            anyhow::bail!("{flag} must be greater than zero");
        }
    }
    if let Some(chunk) = crate::prefill_batch::effective_chunk(args.batch_size, args.ubatch_size) {
        // Both spellings, from one number and one array of names: the
        // private decode loop and the batch scheduler each read their
        // own variable, and an operator who names `-ub` must not have
        // to know which path this server happens to be serving on.
        for key in crate::prefill_batch::PREFILL_CHUNK_ENV_KEYS {
            // SAFETY: called before the runtime starts worker threads.
            unsafe { std::env::set_var(key, chunk.to_string()) };
        }
    }
    if let Some(n_batch) = args.batch_size {
        // `-b` alone, for `/infill`'s prompt budget (`prefill_batch`).
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var(crate::prefill_batch::LOGICAL_BATCH_ENV, n_batch.to_string()) };
    }

    if let Some(budget) = args.reasoning_budget {
        // The same range check the request field applies, so the flag
        // and the field cannot admit different values.
        crate::reasoning_budget::BudgetTokens::parse(budget)
            .map_err(|why| anyhow::anyhow!("--reasoning-budget: {why}"))?;
        // SAFETY: called before the runtime starts worker threads.
        unsafe {
            std::env::set_var(
                crate::reasoning_budget::SERVER_DEFAULT_ENV,
                budget.to_string(),
            )
        };
    }
    if let Some(on) = args.prompt_hints {
        // SAFETY: called before the runtime starts worker threads.
        unsafe {
            std::env::set_var(
                crate::prompt_hint::PROMPT_HINTS_ENV,
                if on { "on" } else { "off" },
            )
        };
    }
    if args.prefill_assistant {
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var(crate::continuation::PREFILL_ASSISTANT_ENV, "1") };
    } else if args.no_prefill_assistant {
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var(crate::continuation::PREFILL_ASSISTANT_ENV, "0") };
    }

    if args.cont_batching {
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var("FRINK_CONTINUOUS_BATCHING", "1") };
    } else if args.no_cont_batching {
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var("FRINK_CONTINUOUS_BATCHING", "0") };
    } else if args.parallel.is_some() {
        // llama.cpp `-np` is only meaningful with continuous batching.
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var("FRINK_CONTINUOUS_BATCHING", "1") };
    }

    let existing = std::env::var(crate::sampling_defaults::ENV).ok();
    if let Some(value) = args.sampling.lowered(existing.as_deref())? {
        // SAFETY: called before the runtime starts worker threads.
        unsafe { std::env::set_var(crate::sampling_defaults::ENV, value) };
    }

    Ok(())
}

/// `--api-key` and `--api-key-file` as one `FRINK_API_KEY`, or `None`
/// when neither was given. A file without a key is refused: passing the
/// flag asked for the routes to be closed.
fn api_key_row(keys: &[String], files: &[std::path::PathBuf]) -> anyhow::Result<Option<String>> {
    let mut rows = keys.to_vec();
    for path in files {
        let text = std::fs::read_to_string(path)
            .map_err(|e| anyhow::anyhow!("reading --api-key-file {}: {e}", path.display()))?;
        let row = crate::api_keys::row_from_file(&text);
        if row.is_empty() {
            anyhow::bail!(
                "--api-key-file {} is empty: no key would leave every route open, \
                 which is the opposite of what passing the flag asked for",
                path.display()
            );
        }
        rows.push(row);
    }
    Ok((!rows.is_empty()).then(|| rows.join(",")))
}

#[cfg(test)]
mod tests;
