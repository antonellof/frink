//! Encoding a prompt's images: after the request holds its place in the
//! queue, and one prompt at a time.
//!
//! The encoder is the dearest thing an image request asks for, and each
//! request runs it on its own thread. So a request is admitted first
//! (`admit` in [`super::chunks`]: the refusals that no waiting would
//! change, then the queue slot), and only then waits for its turn here.
//! Nothing below this does either: two requests' encoders would share the
//! CPU's threads, or interleave command buffers on the one Metal queue
//! (`VisionSession`), each holding its image's activations. llama-server
//! encodes on its slot loop, so one at a time as well.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use frink_models::mmproj::config::{MmprojError, VisionTower};
use frink_models::mmproj::decode::{Chunk, EncoderDevice, PlannedPart};

use super::{encoder_device, projector_error};
use crate::cancel::CancelToken;
use crate::generate::DecodeError;
use crate::prompt_input::RequestMedia;

/// A loaded projector, and the line of prompts waiting for it.
pub(crate) struct ImageEncoder {
    pub(crate) tower: VisionTower,
    /// The mmproj file, so a model put to sleep wakes with it.
    pub(crate) path: PathBuf,
    pub(crate) turns: EncodeTurns,
    /// Where its images are encoded ([`encoder_device`]).
    pub(crate) device: EncoderDevice,
}

impl ImageEncoder {
    pub(crate) fn new(tower: VisionTower, path: PathBuf) -> Self {
        ImageEncoder {
            tower,
            path,
            turns: EncodeTurns::default(),
            device: encoder_device(),
        }
    }
}

/// One prompt encodes at a time, in the order they came.
#[derive(Default)]
pub(crate) struct EncodeTurns(Arc<Turns>);

#[derive(Default)]
struct Turns {
    line: Mutex<Line>,
    moved: Condvar,
}

#[derive(Default)]
struct Line {
    encoding: bool,
    waiting: VecDeque<u64>,
    next_ticket: u64,
}

impl Turns {
    fn line(&self) -> MutexGuard<'_, Line> {
        self.line.lock().unwrap_or_else(|p| p.into_inner())
    }
}

/// The right to encode. Dropping it, on any way out, lets the next
/// prompt encode.
pub(crate) struct EncodeTurn(Arc<Turns>);

impl Drop for EncodeTurn {
    fn drop(&mut self) {
        self.0.line().encoding = false;
        self.0.moved.notify_all();
    }
}

impl EncodeTurns {
    /// Waits for this prompt's turn. `None` when `cancel` is set first:
    /// the wait ends there, and the place in line is given up.
    pub(crate) fn wait(&self, cancel: Option<&CancelToken>) -> Option<EncodeTurn> {
        let turns = &self.0;
        let ticket = {
            let mut line = turns.line();
            if !line.encoding && line.waiting.is_empty() {
                line.encoding = true;
                return Some(EncodeTurn(Arc::clone(turns)));
            }
            let ticket = line.next_ticket;
            line.next_ticket += 1;
            line.waiting.push_back(ticket);
            ticket
        };
        // Registered with the line unlocked: a token already cancelled
        // runs its hook here and now. The hook takes the lock, so it
        // cannot fall between the question below and the wait.
        if let Some(cancel) = cancel {
            let turns = Arc::clone(turns);
            cancel.on_cancel(move || {
                drop(turns.line());
                turns.moved.notify_all();
            });
        }
        let mut line = turns.line();
        loop {
            if cancel.is_some_and(CancelToken::is_cancelled) {
                line.waiting.retain(|t| *t != ticket);
                // Whoever was behind this one may be first now.
                turns.moved.notify_all();
                return None;
            }
            if !line.encoding && line.waiting.front() == Some(&ticket) {
                line.waiting.pop_front();
                line.encoding = true;
                return Some(EncodeTurn(Arc::clone(turns)));
            }
            line = turns.moved.wait(line).unwrap_or_else(|p| p.into_inner());
        }
    }

    /// Prompts waiting behind the one encoding.
    #[cfg(test)]
    pub(crate) fn waiting(&self) -> usize {
        self.0.line().waiting.len()
    }
}

/// `chunks` with their images encoded, in turn ([`in_turn`]). Without one
/// there is nothing to wait for.
pub(super) fn encoded<T>(
    encoder: &ImageEncoder,
    chunks: Vec<Chunk<PlannedPart>>,
    media: &RequestMedia,
    seat: T,
    cancel: Option<&CancelToken>,
) -> Result<Option<(Vec<Chunk>, T)>, DecodeError> {
    let has_image = chunks.iter().any(|c| matches!(c, Chunk::Image(_)));
    let encode = |stopped: &dyn Fn() -> bool| {
        let tower = &encoder.tower;
        tower.encode_chunks(chunks, media.images(), encoder.device, stopped)
    };
    if has_image {
        in_turn(&encoder.turns, seat, cancel, encode)
    } else {
        let chunks = encode(&|| false).map_err(projector_error)?;
        Ok(Some((chunks, seat)))
    }
}

/// Runs `encode` in turn for a prompt that was admitted as `seat`,
/// handing the seat on with the chunks; `None` when the request was
/// cancelled first. Every other way out, an unwind included, drops the
/// seat, and with it the queue slot it holds.
pub(super) fn in_turn<T>(
    turns: &EncodeTurns,
    seat: T,
    cancel: Option<&CancelToken>,
    encode: impl FnOnce(&dyn Fn() -> bool) -> Result<Vec<Chunk>, MmprojError>,
) -> Result<Option<(Vec<Chunk>, T)>, DecodeError> {
    let stopped = || cancel.is_some_and(CancelToken::is_cancelled);
    let Some(_turn) = turns.wait(cancel) else {
        return Ok(None);
    };
    match encode(&stopped) {
        Ok(chunks) => Ok(Some((chunks, seat))),
        Err(MmprojError::Stopped) => Ok(None),
        Err(e) => Err(projector_error(e)),
    }
}

#[cfg(test)]
mod tests;
