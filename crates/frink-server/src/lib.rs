//! frink-server: OpenAI-compatible HTTP surface (`/health`,
//! `/v1/models`, `/v1/chat/completions`, `/v1/completions`,
//! `/v1/tokenize`, `/v1/detokenize`, `/v1/embeddings`) over the
//! frink-models decoder, plus a whole-response cache for exact-repeat
//! requests (see `cache` module). Loads a real GGUF checkpoint and its
//! own real tokenizer when `-m`/`--model` or `FRINK_MODEL_PATH` is set
//! (see `model` module). Supports sampling
//! (temperature/top_p/top_k/repetition_penalty), stop sequences, and SSE
//! streaming (see `generate` module).
//!
//! Concurrency: the loaded model
//! (`Model`) is immutable once loaded and shared via `Arc`, not locked
//! behind a `Mutex` -- there is no shared mutable decoder state for
//! concurrent requests to contend on or for one panicking request to
//! poison. The *pointer* to it is swappable (`AppState::active`, behind
//! an `RwLock` held only long enough to clone one `Arc`), which is what
//! `/admin/models/load` swaps; a request that has already cloned its
//! handle finishes against the exact weights it started on, and the old
//! model is freed when the last such request lets go.
//! Each request builds its own KV cache (see `generate::generate`)
//! and runs its decode loop on tokio's blocking-thread pool via
//! `spawn_blocking`, so CPU-bound generation no longer blocks the async
//! reactor threads -- multiple requests can decode genuinely
//! concurrently, bounded by that pool rather than serialized through one
//! lock. Only the small whole-response cache is still mutable shared
//! state, and it's locked only for the brief get/put around it, never
//! across a decode.
//!
//! Streaming scope: when `stream: true` and tools are inactive, each
//! decoded chunk is pushed through a bounded `mpsc` channel from the
//! blocking generate task into the SSE writer so time-to-first-byte
//! overlaps with ongoing decode. Under continuous batching the batch
//! worker emits the same incremental chunks as the private decode loop.

#![warn(clippy::undocumented_unsafe_blocks)]

mod activate;
mod admin;
#[cfg(unix)]
mod agent_sessions;
#[cfg(not(unix))]
#[path = "agent_sessions/elsewhere.rs"]
mod agent_sessions;
pub mod agents;
mod answer_tokens;
mod anthropic;
mod api_error;
mod api_keys;
mod app_state;
mod apply_template;
mod attribution;
mod best_of;
mod budget;
mod cache_admin;
mod cache_salt;
mod cancel;
mod chat_completions;
mod chat_params;
mod chat_prompt;
mod chat_reply;
mod chat_request;
mod chat_stream_choice;
mod chat_template;
mod choice_stream;
mod cli;
mod completion;
#[cfg(all(test, feature = "metal"))]
mod concurrent_metal_tests;
mod continuation;
mod control_text;
mod conversations;
mod decode_task;
mod draft_tally;
mod embeddings;
#[cfg(test)]
mod engine_context_tests;
#[cfg(test)]
mod engine_serve_tests;
mod field_support;
mod generate;
mod grammar_request;
mod health;
mod host;
mod journal;
mod json_mode;
mod limits;
mod live;
pub mod llama_env;
mod llama_error;
#[cfg(test)]
mod llama_grammars;
#[cfg(test)]
mod llama_renders;
#[cfg(test)]
mod llama_replies;
mod loaded;
mod loaded_line;
mod logit_bias;
mod logprobs;
mod lora;
mod mcp;
mod media;
mod metrics;
mod model;
mod off_worker;
mod openai_extra;
mod output;
mod policy;
mod prefill_batch;
mod prompt_hint;
mod prompt_input;
mod props;
mod reasoning_budget;
mod reasoning_format;
mod reasoning_tokens;
mod reply_reader;
mod request_defaults;
mod request_tail;
mod rerank;
mod response_cache;
pub(crate) mod responses;
mod resume;
mod round_robin;
mod router;
mod run_generation;
mod sample_step;
mod sampling_defaults;
mod sampling_knobs;
mod sampling_loop;
mod score;
mod security;
mod served_model;
mod server_draft;
mod serving;
mod session;
mod shutdown;
mod slots;
mod srvlog;
mod sse;
mod startup;
mod stats;
mod status_routes;
mod stream_events;
#[cfg(test)]
mod suppress_tests;
mod tasks;
mod text_lead;
#[cfg(test)]
mod text_part_tests;
mod thought_tags;
mod token_mask;
mod token_probs;
mod tool_grammar;
mod unimplemented_fields;
mod unsupported_sampling;

use crate::off_worker::{off_worker, OffWorker};
use std::cell::RefCell;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use axum::{
    extract::State,
    http::StatusCode,
    response::sse::{Event, Sse},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};

pub use admin::usable::{usable_models, UsableModel};
use cli::apply_cli_overrides;
pub use cli::{
    asked::{first_key, Asked},
    ServerArgs, BUILT_WITH_CUDA, BUILT_WITH_METAL,
};

use frink_core::cache::KvBlockPool;
use frink_models::kimi_tokenizer::KimiTokenizer;
use frink_models::sampling::SamplingParams;
use frink_models::tokenizer::{SpecialTokens, StopTokens, SuppressedTokens};
use frink_models::{stop_strings as stop, utf8_stream};
use frink_models::{
    Decoder, Deepseek4Engine, Gemma4Engine, Glm5NextEngine, Inkling2Engine, KimiEngine,
    Metis16Engine, MlaEngine, NemochonkEngine, PrefixCache, Qwen4expEngine, RwkvEngine, Scope,
    Zaya1Engine,
};
#[cfg(test)]
use generate::FinishReason;
use generate::GenerationParams;
pub(crate) use loaded::{ActiveModel, Loaded, SleptModel};
use metrics::metrics;
use model::ServerTokenizer;
use rerank::encoder_endpoints;
use response_cache::ResponseCache;
use sampling_knobs::SamplingKnobs;

pub(crate) use activate::*;
pub(crate) use api_error::*;
pub(crate) use app_state::*;
pub(crate) use chat_completions::*;
pub(crate) use chat_prompt::*;
pub(crate) use chat_reply::*;
pub(crate) use chat_request::*;
pub(crate) use router::*;
pub(crate) use run_generation::*;
pub(crate) use served_model::*;
pub use startup::run_server;
pub(crate) use startup::*;
pub(crate) use status_routes::*;

#[cfg(test)]
pub(crate) mod tests;
