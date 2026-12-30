//! Ctrl-C, SIGTERM and a closed terminal, which is how a server with agents
//! usually ends.
//!
//! A program of a session is in a process group of its own, so the
//! terminal's signal does not reach it. The server ends them first, then
//! dies of the signal as it would have. Without this they would end too, at
//! the end of their input, but what they had started might not.

use std::sync::Arc;

use tokio::signal::unix::{signal, SignalKind};

use super::AgentSessions;

/// Listens from here on. A signal the server was started ignoring (`nohup`)
/// stays ignored.
pub(crate) fn end_with(sessions: &Arc<AgentSessions>) -> std::io::Result<()> {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    for number in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
        if ignored(number) {
            continue;
        }
        let mut arrives = signal(SignalKind::from_raw(number))?;
        let tx = tx.clone();
        tokio::spawn(
            async move { while arrives.recv().await.is_some() && tx.send(number).is_ok() {} },
        );
    }
    let sessions = Arc::clone(sessions);
    tokio::spawn(async move {
        let Some(number) = rx.recv().await else {
            return;
        };
        // A second one does not wait.
        tokio::select! {
            () = sessions.close() => {}
            _ = rx.recv() => {}
        }
        // The handler that does this otherwise may have come second.
        frink_models::expert_profile::write_all();
        // SAFETY: both take integers. The default action of all three ends
        // the process.
        unsafe {
            libc::signal(number, libc::SIG_DFL);
            libc::raise(number);
        }
    });
    Ok(())
}

fn ignored(number: libc::c_int) -> bool {
    // SAFETY: `sigaction` is plain data that zero is a value of, and with no
    // new action given the call only fills it.
    unsafe {
        let mut now: libc::sigaction = std::mem::zeroed();
        libc::sigaction(number, std::ptr::null(), &mut now) == 0
            && now.sa_sigaction == libc::SIG_IGN
    }
}
