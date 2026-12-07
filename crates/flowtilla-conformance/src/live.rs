//! Registry of process groups started by the harness, plus the SIGINT/SIGTERM
//! sweeper that takes them down when the harness itself is killed.
//!
//! Every target server is spawned with `process_group(0)`, so its pid is its
//! process group id. `register` remembers such a pgid from right after spawn
//! until `stop` has reaped the child and `release`d the slot. `kill_all`
//! signals every still-registered group.
//!
//! Reaping and slot release are two separate steps. `stop` releases its slot
//! right after the reap and before returning, but between the reap and that
//! one store the slot still names a dead group: if the kernel recycled the
//! pgid for a brand-new process group inside the window, `kill_all` could in
//! theory signal the wrong group. The window is a single store wide, which is
//! the smallest this design can offer without holding a lock (locks are
//! banned in this crate).

use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::task::Poll;
use std::time::Duration;

use rustix::process::{Pid, Signal, kill_process_group};
use tokio::signal::unix::{SignalKind, signal as install_unix_signal};

const SLOTS: usize = 64;

static LIVE: [AtomicI32; SLOTS] = [const { AtomicI32::new(0) }; SLOTS];
static SIGNAL_THREAD_DONE: AtomicBool = AtomicBool::new(false);
static SIGNALED: AtomicBool = AtomicBool::new(false);

/// The flag store/load and the slot register/scan below all use `SeqCst` on
/// both sides to close the spawn race: the signal thread TERMs, sleeps, KILLs
/// every registered group, while the main thread may still be spawning. With
/// one total modification order for the flag store and the slot store, the
/// interleaving where the KILL sweep misses the new slot AND the spawn's
/// `signaled()` check misses the flag cannot happen: either the sweep sees the
/// slot, or spawn sees the flag and stops the child at once. Weaker orderings
/// would allow both misses.
///
/// True once the guard thread has caught SIGINT/SIGTERM and taken over the
/// shutdown of the process.
pub(crate) fn signaled() -> bool {
    SIGNALED.load(Ordering::SeqCst)
}

/// Claim the first empty slot for `pgid`. Returns the slot index, or `None`
/// when the table is full; the caller must then refuse to run that server.
pub(crate) fn register(pgid: i32) -> Option<usize> {
    register_in(&LIVE, pgid)
}

/// Free the slot returned by [`register`].
pub(crate) fn release(slot: usize) {
    release_in(&LIVE, slot);
}

/// Send `signal` to every registered (reaped-not-yet-released included)
/// process group. The `SeqCst` scan pairs with `register`: a group spawned
/// concurrently with a sweep is seen here unless the spawner already saw the
/// signal flag. Errors are ignored: a group that is already gone has
/// reached exactly the state the caller wanted.
pub(crate) fn kill_all(signal: Signal) {
    for slot in &LIVE {
        let pgid = slot.load(Ordering::SeqCst);
        if pgid == 0 {
            continue;
        }
        let Some(pgid) = Pid::from_raw(pgid) else {
            continue;
        };
        let _ = kill_process_group(pgid, signal);
    }
}

/// Spawn the single signal-guard thread once per process. On SIGINT/SIGTERM
/// it TERMs every live group, waits 500 ms for them to exit, then KILLs them
/// and exits the harness with 130. If the thread, the runtime, or a signal
/// handler cannot be built, a warning goes to stderr and the harness runs
/// without the handler.
pub(crate) fn install_signal_thread() {
    if SIGNAL_THREAD_DONE
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    if let Err(e) = std::thread::Builder::new()
        .name("flowtilla-signal-guard".to_owned())
        .spawn(signal_guard)
    {
        eprintln!("signal guard: cannot spawn signal thread: {e}; running without handler");
    }
}

fn signal_guard() {
    let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        eprintln!("signal guard: cannot build tokio runtime; running without signal handler");
        return;
    };
    if !runtime.block_on(wait_for_signal()) {
        return;
    }
    // Advertise the takeover before the first kill: the main thread parks on
    // this flag so its normal-run exit code cannot race with the 130 below.
    // `SeqCst` pairs with `signaled()` and `register`: see the note there.
    SIGNALED.store(true, Ordering::SeqCst);
    kill_all(Signal::TERM);
    std::thread::sleep(Duration::from_millis(500));
    kill_all(Signal::KILL);
    std::process::exit(130);
}

/// Wait for SIGINT or SIGTERM without the `macros` feature: drive both
/// `recv()` futures by hand through `poll_fn`. Returns `true` on signal,
/// `false` when a handler could not be installed (warning already printed).
async fn wait_for_signal() -> bool {
    let (Ok(mut interrupt), Ok(mut terminate)) = (
        install_unix_signal(SignalKind::interrupt()),
        install_unix_signal(SignalKind::terminate()),
    ) else {
        eprintln!("signal guard: cannot install signal handlers; running without signal handler");
        return false;
    };
    let mut interrupt = Box::pin(interrupt.recv());
    let mut terminate = Box::pin(terminate.recv());
    std::future::poll_fn(|cx| {
        if Future::poll(interrupt.as_mut(), cx).is_ready() {
            return Poll::Ready(true);
        }
        if Future::poll(terminate.as_mut(), cx).is_ready() {
            return Poll::Ready(true);
        }
        Poll::Pending
    })
    .await
}

fn register_in(table: &[AtomicI32], pgid: i32) -> Option<usize> {
    for (slot, entry) in table.iter().enumerate() {
        // `SeqCst` pairs with the flag store in `signal_guard`: either this
        // store is visible to the sweep, or the spawn's `signaled()` check
        // sees the flag.
        if entry
            .compare_exchange(0, pgid, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            return Some(slot);
        }
    }
    None
}

fn release_in(table: &[AtomicI32], slot: usize) {
    if let Some(entry) = table.get(slot) {
        entry.store(0, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn new_table(n: usize) -> Vec<AtomicI32> {
        (0..n).map(|_| AtomicI32::new(0)).collect()
    }

    #[test]
    fn register_fills_distinct_slots() {
        let table = new_table(4);
        assert!(matches!(register_in(&table, 101), Some(0)));
        assert!(matches!(register_in(&table, 202), Some(1)));
        assert_eq!(table[0].load(Ordering::Acquire), 101);
        assert_eq!(table[1].load(Ordering::Acquire), 202);
    }

    #[test]
    fn release_frees_a_slot_for_reuse() {
        let table = new_table(2);
        assert!(matches!(register_in(&table, 11), Some(0)));
        assert!(matches!(register_in(&table, 22), Some(1)));
        release_in(&table, 0);
        assert_eq!(table[0].load(Ordering::Acquire), 0);
        assert!(matches!(register_in(&table, 33), Some(0)));
        assert_eq!(table[0].load(Ordering::Acquire), 33);
    }

    #[test]
    fn full_table_returns_none() {
        let table = new_table(2);
        assert!(register_in(&table, 1).is_some());
        assert!(register_in(&table, 2).is_some());
        assert!(register_in(&table, 3).is_none());
        assert_eq!(table[0].load(Ordering::Acquire), 1);
        assert_eq!(table[1].load(Ordering::Acquire), 2);
    }
}
