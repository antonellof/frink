//! Work whose cost a client chooses, off the async workers.
//!
//! The server has two async workers by default, and everything that is not
//! decoding runs there: new connections, `/health`, the sending of tokens.
//! A schema or a grammar can take a few tenths of a second to compile, and
//! two such requests would stop all of that. So the functions that convert
//! or compile one ask for an [`OffWorker`], and only [`off_worker`] has
//! one to give: a handler that calls them itself does not build.

use tokio::sync::Semaphore;

use crate::ApiError;

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::hold;

/// Shown by work that runs on the blocking pool.
pub(crate) struct OffWorker(());

#[cfg(test)]
impl OffWorker {
    /// For a test that has no worker to hold up.
    pub(crate) const TEST: &'static OffWorker = &OffWorker(());
}

/// How many grammars are made at once. Each takes a core from the decode and
/// a thread from the pool that loads models and saves slots.
const AT_ONCE: usize = 2;

static PLACES: Semaphore = Semaphore::const_new(AT_ONCE);

/// Runs `work` on the blocking pool.
///
/// `constrained` says that the request has a grammar, a schema or tools.
/// Beyond [`AT_ONCE`] of those, a request waits for its turn, in order and
/// without a thread; one without any never waits.
pub(crate) async fn off_worker<T: Send + 'static>(
    constrained: bool,
    work: impl FnOnce(&OffWorker) -> Result<T, ApiError> + Send + 'static,
) -> Result<T, ApiError> {
    let place = match constrained {
        true => Some(PLACES.acquire().await.expect("never closed")),
        false => None,
    };
    tokio::task::spawn_blocking(move || {
        // Held to the end of the work, also if the client has gone.
        let _place = place;
        work(&OffWorker(()))
    })
    .await
    .map_err(crate::join_error_response)?
}
