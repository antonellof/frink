//! Shared token-generation loop for both the non-streaming and SSE
//! streaming `/v1/chat/completions` paths: sampling
//! (temperature/top-p/top-k/repetition penalty) with a greedy-argmax
//! path at `temperature<=0.0`,
//! plus stop-sequence handling that's correct even when a stop string
//! spans more than one generated token.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::policy::anchor::{decode_slide, AnchorState, SlidingRequest, WindowPolicy};
use crate::policy::pool_budget::SWA_RETAIN_GAP;
use crate::policy::radix::rows::Rows;
use crate::policy::radix::{Handle, SaltedRadix};
use frink_core::cache::{
    KvBlockPool, KvCache, PageGroup, PagedKvCache, PagedStoreExhausted, SharedPagedKv,
};
use frink_models::decoder::RowLayout;
use frink_models::mmproj::cursor::{CacheRows, Cursor, RopePos};
use frink_models::sampling::SamplingParams;
use frink_models::tokenizer::StopTokens;
use frink_models::{Decoder, Engine, PrefixCache, PromptKey, Scope, TextTokenizer};

use crate::budget::ContextCeiling;

use crate::model::ServerTokenizer;

mod decode;
mod decode_error;
mod dedicated;
mod engine;
mod kv;
mod kv_config;
pub(crate) mod kv_pool;
mod output;
mod paged_acquire;
mod paged_admit;
mod paged_lease;
mod paged_swap;
mod params;
use kv_pool::acquire_pooled_caches;
pub(crate) use paged_admit::{for_choices, PagedRoom};
pub(crate) use paged_swap::check_swap as check_paged_swap;

pub(crate) use decode::*;
pub(crate) use decode_error::*;
pub(crate) use dedicated::*;
pub(crate) use engine::*;
pub(crate) use kv::*;
pub(crate) use kv_config::*;
pub(crate) use output::*;
pub(crate) use paged_acquire::*;
pub(crate) use paged_lease::*;
pub(crate) use params::*;

#[cfg(test)]
mod tests;
