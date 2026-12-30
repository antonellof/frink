//! [`crate::agent_sessions`] on a system without process groups and file
//! modes: `--agent-dir` is refused, and the routes are not there.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use crate::{api_keys::KeyRing, AppState};

/// There is none.
pub(crate) enum AgentSessions {}

impl AgentSessions {
    pub(crate) fn listen(&self, _: SocketAddr) {
        match *self {}
    }

    pub(crate) async fn close(&self) {
        match *self {}
    }
}

pub(crate) fn from_startup(
    named: &[PathBuf],
    _: &str,
    _: Option<Arc<KeyRing>>,
) -> Result<Option<Arc<AgentSessions>>, String> {
    if named.is_empty() {
        return Ok(None);
    }
    Err("--agent-dir works on macOS and Linux only".into())
}

pub(crate) fn end_at_signal(sessions: &Arc<AgentSessions>) -> std::io::Result<()> {
    match **sessions {}
}

pub(crate) fn routes(_: &Arc<AppState>) -> axum::Router<Arc<AppState>> {
    axum::Router::new()
}
