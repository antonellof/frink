//! The batcher's tests, grouped by what they hold the scheduler to.
//!
//! They live under `batch` rather than beside one submodule because
//! what almost all of them cover is the *tick* -- admission, prefill,
//! decode and flush composed -- which is the whole module and not any
//! one file in it. The fixtures they share are here; each group below
//! uses them.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::sync::{Arc, Barrier, Mutex};
use std::thread;

use frink_core::cache::KvCache;
use frink_models::config::test_dense_fixture;
use frink_models::mmproj::cursor::Cursor;
use frink_models::sampling::{Sampler, SamplingParams};
use frink_models::tokenizer::StopTokens;
use frink_models::Decoder;

use crate::budget::ContextCeiling;
use crate::cancel::CancelToken;
use crate::generate::{DecodeError, FinishReason, GenerationParams, PagedKvConfig, Usage};

use super::answer::Answer;
use super::batcher::ContinuousBatcher;
use super::block_budget::BlockBudget;
use super::config::{BatcherConfig, BatcherEvent, DecodeFn, DEFAULT_KV_BLOCK_SIZE};
use super::counters::Counters;
use super::growth::Reservation;
use super::prefill::{Prefill, PrefillState};
use super::prompt::BatchPrompt;
use super::queue::{AbortId, AbortInbox, QueueGate};
use super::row::{Job, RowKv, Rows, Slot};
use super::status::{PoolUsage, PrefillSnapshot};
use super::worker::{admit, apply_aborts, batch_status};

mod admission;
#[cfg(feature = "metal")]
mod ahead;
mod batching;
mod cancel;
mod forks;
mod growth;
mod images;
mod ngram;
mod overlap;
mod preempt;
mod priority;
mod queue;
mod radix;
mod recompute;
mod rows;
mod speculate;
mod status;
mod unusable;

/// Bounds an image only, so no text prompt reads it.
const N_BATCH: usize = 2048;

fn tiny_decoder() -> Arc<Decoder> {
    let cfg = test_dense_fixture();
    let vocab = cfg.vocab_size;
    Arc::new(Decoder::new_random_small(cfg, 2, vocab))
}

/// `tiny_decoder`'s config with no weight of a multiple of 4 rows. ggml's
/// F32 `tinyBLAS` takes those from two columns on
/// (`frink_core::ggml_f32::takes_sgemm`, #918), so only such a decoder
/// gives a batch and its rows one at a time the same bits on every host.
pub(crate) fn one_kernel_config() -> frink_models::ModelConfig {
    let mut cfg = test_dense_fixture();
    cfg.hidden_dim = 18;
    cfg.n_heads = 3;
    cfg.n_kv_heads = 1;
    cfg.head_dim = 2;
    cfg.vocab_size = 31;
    cfg.moe.hidden_dim = 18;
    cfg.moe.expert_ffn_dim = 27;
    cfg
}

fn one_kernel_decoder() -> Arc<Decoder> {
    let cfg = one_kernel_config();
    let vocab = cfg.vocab_size;
    Arc::new(Decoder::new_random_small(cfg, 2, vocab))
}

fn greedy_params(max_tokens: usize, seed: u64) -> GenerationParams {
    GenerationParams {
        priority: None,
        cache_salt: None,
        prompt_logprobs: None,
        reports: crate::token_probs::Reports::Nothing,
        n: 1,
        interleave_choices: false,
        logit_bias: crate::logit_bias::LogitBias::default(),
        keep_special_tokens: false,
        control_text: Default::default(),
        truncate_prompt_tokens: None,
        token_mask: crate::token_mask::TokenMask::default(),
        reasoning: None,
        max_tokens,
        // `SamplingParams::default()` IS greedy with every filter
        // off, so restating its fields here would be a second copy of
        // the defaults that could drift from the first.
        sampling: SamplingParams::default(),
        seed,
        stop: vec![],
        stop_token_ids: Vec::new(),
        grammar: None,
        grammar_type: crate::grammar_request::GrammarType::User,
        cancel: None,
        serving: None,
        live: None,
        ignore_eos: false,
        reasoning_budget: crate::reasoning_budget::ReasoningBudget::Unrestricted,
        lora: None,
    }
}

fn identity_decode() -> DecodeFn {
    Arc::new(|ids: &[usize]| ids.iter().map(|id| b'A' + (*id as u8 % 26)).collect())
}

/// `identity_decode`'s output as text, for tests that need to reason
/// about characters rather than bytes. ASCII by construction, so this
/// cannot be the lossy step the code under test is about.
fn identity_decode_text(ids: &[usize]) -> String {
    String::from_utf8(identity_decode()(ids)).expect("identity_decode is ASCII")
}

fn sequential_ids(decoder: &Decoder, prompt: &[usize], params: &GenerationParams) -> Vec<usize> {
    let mut caches: Vec<KvCache> = decoder.config.new_kv_caches();
    let mut pos = 0;
    let mut logits = Vec::new();
    for &tok in prompt {
        logits = decoder.forward_token(tok, pos, &mut caches);
        pos += 1;
    }
    let mut sampler = Sampler::new(params.seed);
    let mut generated = Vec::new();
    for _ in 0..params.max_tokens {
        // The empty prompt half mirrors `sample_step::sample_next`,
        // which is what the batcher goes through: this reference decode
        // has to make the SAME penalty-window choice the server makes,
        // or it stops being a reference. See the note there.
        let next = sampler
            .sample(
                &logits,
                &params.sampling,
                frink_models::PenaltyWindow::new(&[], &generated),
            )
            .unwrap();
        generated.push(next);
        logits = decoder.forward_token(next, pos, &mut caches);
        pos += 1;
    }
    generated
}

/// The KV shape of `tiny_decoder`, for pricing a refusal in bytes.
fn test_shape() -> frink_models::KvShape {
    frink_models::KvShape::from_config(&test_dense_fixture(), frink_models::KvElem::F32)
}

/// A ledger with no budget configured, for tests that are not
/// about admission.
fn no_budget() -> BlockBudget {
    BlockBudget::new(
        DEFAULT_KV_BLOCK_SIZE,
        None,
        Arc::new(ContextCeiling::new(None, test_shape())),
    )
}

fn budget(block_size: usize, total: Option<usize>) -> BlockBudget {
    BlockBudget::new(
        block_size,
        total,
        Arc::new(ContextCeiling::new(None, test_shape())),
    )
}

fn finished_result(
    event: BatcherEvent,
) -> Result<(FinishReason, Vec<usize>, String, Usage), DecodeError> {
    match event {
        BatcherEvent::Finished { result, .. } => result.map(|f| (f.finish, f.ids, f.text, f.usage)),
        BatcherEvent::Chunk { .. } => panic!("expected finished event, got chunk"),
    }
}

fn test_slot(max_tokens: usize, seed: u64) -> (Slot, mpsc::Receiver<BatcherEvent>) {
    let (tx, rx) = mpsc::channel();
    let params = greedy_params(max_tokens, seed);
    (
        Slot {
            prompt: Vec::new().into(),
            kv: RowKv::Contiguous(Vec::new()),
            at: Cursor::default(),
            logits: Vec::new(),
            answer: Answer::fresh(&params, 0, None),
            max_tokens,
            stop_tokens: StopTokens::default(),
            params,
            reply: tx,
            abort: AbortId(0),
            blocks: 1,
            lifetime_blocks: 1,
            finish: None,
            error: None,
            drafter: None,
            pending: None,
        },
        rx,
    )
}

fn budget_config(block_size: usize, blocks: usize) -> BatcherConfig {
    BatcherConfig {
        prefill_chunk: 1,
        kv_block_size: block_size,
        kv_blocks: Some(blocks),
        ..BatcherConfig::default()
    }
}

fn cancellable_params(max_tokens: usize, seed: u64) -> (GenerationParams, CancelToken) {
    let token = CancelToken::new();
    let mut params = greedy_params(max_tokens, seed);
    params.cancel = Some(token.clone());
    (params, token)
}

fn abortable_job(abort: AbortId, prompt: Vec<usize>) -> (Job, mpsc::Receiver<BatcherEvent>) {
    let (tx, rx) = mpsc::channel();
    (
        Job {
            prompt: prompt.into(),
            params: greedy_params(4, 1),
            stop_tokens: StopTokens::from_eos(None),
            reply: tx,
            abort,
            blocks: 1,
            skips: 0,
            waited: 0,
            answer: None,
        },
        rx,
    )
}
