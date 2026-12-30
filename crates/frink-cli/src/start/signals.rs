//! Ctrl-C while an agent runs belongs to the agent.
//!
//! The terminal sends it to both. This process only notes it, so that it
//! is still there to give the agent's exit code and to clean up. A
//! request to end that was sent to this process alone is passed on.

use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

static CAUGHT: AtomicBool = AtomicBool::new(false);
static AGENT: AtomicI32 = AtomicI32::new(0);

/// Whether a signal to stop has come since [`take_over`].
pub(super) fn interrupted() -> bool {
    CAUGHT.load(Ordering::SeqCst)
}

/// Names the process that SIGTERM and SIGHUP are passed on to.
pub(super) fn pass_on_to(pid: u32) {
    AGENT.store(pid as i32, Ordering::SeqCst);
}

/// The agent is gone, and its process number may be another's by now.
pub(super) fn pass_on_to_nobody() {
    AGENT.store(0, Ordering::SeqCst);
}

#[cfg(unix)]
extern "C" fn on_signal(signal: libc::c_int) {
    CAUGHT.store(true, Ordering::SeqCst);
    let agent = AGENT.load(Ordering::SeqCst);
    if agent > 0 && (signal == libc::SIGTERM || signal == libc::SIGHUP) {
        // SAFETY: `kill` takes two integers and may be called from a
        // signal handler.
        unsafe { libc::kill(agent, signal) };
    }
}

#[cfg(unix)]
pub(super) fn take_over() {
    for signal in [libc::SIGINT, libc::SIGQUIT, libc::SIGTERM, libc::SIGHUP] {
        // SAFETY: `on_signal` is an `extern "C" fn(c_int)`, lives as long
        // as the program, and only touches atomics and calls `kill`. A
        // handler, unlike an ignored signal, is not inherited by the
        // programs started later. What the parent had ignored (`nohup`)
        // stays ignored.
        unsafe {
            let before = libc::signal(signal, on_signal as *const () as libc::sighandler_t);
            if before == libc::SIG_IGN {
                libc::signal(signal, libc::SIG_IGN);
            }
        }
    }
}

#[cfg(not(unix))]
pub(super) fn take_over() {}
