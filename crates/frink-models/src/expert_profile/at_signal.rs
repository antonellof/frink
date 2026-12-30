//! Ctrl-C and SIGTERM, which is how a run and a server usually end:
//! profiles are written, then the program dies of the signal as it would
//! have.
//!
//! The handler only writes a byte to a pipe, which a handler may do; a
//! thread waiting on the pipe does the rest. The handler is gone after
//! its first signal, so a second one ends a program whose disk hangs at
//! once. A signal the program already handles, or was started ignoring
//! (`nohup`), is left alone.

use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Once;

/// The pipe's writing end, -1 before there is one.
static WAKE: AtomicI32 = AtomicI32::new(-1);

extern "C" fn on_signal(signal: libc::c_int) {
    let byte = signal as u8;
    // SAFETY: `write` is async-signal-safe and reads one byte of this
    // frame. The descriptor is open for the life of the process, and one
    // that were not is an error and nothing worse.
    unsafe { libc::write(WAKE.load(Ordering::Relaxed), (&raw const byte).cast(), 1) };
}

/// Installs the handler, once a process.
pub(super) fn write_before_dying() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        if let Err(e) = install() {
            eprintln!("frink: an interrupted run will not write its expert profile: {e}");
        }
    });
}

fn install() -> std::io::Result<()> {
    let mut ends = [0; 2];
    // SAFETY: `pipe` fills the two descriptors it is given room for.
    if unsafe { libc::pipe(ends.as_mut_ptr()) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    for fd in ends {
        // SAFETY: sets a flag of a descriptor just opened.
        unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) };
    }
    let [read_end, write_end] = ends;
    std::thread::Builder::new()
        .name("frink-signal".to_string())
        .spawn(move || {
            let mut byte = 0u8;
            // SAFETY: reads into one byte this thread owns.
            while unsafe { libc::read(read_end, (&raw mut byte).cast(), 1) } != 1 {}
            super::write_all();
            // SAFETY: the handler reset itself (`SA_RESETHAND`), so this
            // is the default action: the process ends.
            unsafe { libc::raise(libc::c_int::from(byte)) };
        })?;
    WAKE.store(write_end, Ordering::Relaxed);
    for signal in [libc::SIGINT, libc::SIGTERM] {
        // SAFETY: both structs are plain data that zero is a value of;
        // `sigaction` reads one and fills the other. The handler has the
        // type it must and does only what a handler may.
        unsafe {
            let mut now: libc::sigaction = std::mem::zeroed();
            libc::sigaction(signal, std::ptr::null(), &mut now);
            if now.sa_sigaction == libc::SIG_DFL {
                let mut ours: libc::sigaction = std::mem::zeroed();
                ours.sa_sigaction = on_signal as *const () as libc::sighandler_t;
                ours.sa_flags = libc::SA_RESETHAND | libc::SA_RESTART;
                libc::sigaction(signal, &ours, std::ptr::null_mut());
            }
        }
    }
    Ok(())
}
