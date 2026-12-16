//! The decode-concurrency gate (`MV1b` slice 3): `serve/engine/vision.py`
//! 37's `threading.Semaphore(4)` as a completion-safe std gate - the slot is
//! released by the guard's `Drop`, panics included.
//!
//! `rust_differs`: a std `Mutex` + `Condvar` where the Python has a
//! `threading.Semaphore` - the workspace bans the lock types for router state
//! (clippy.toml), and this is not router state: the gate is a sync primitive
//! in the pure crate (no tokio), held across a decode that runs on the
//! caller's thread (`spawn_blocking`, like the source read). The file-level
//! allow is the gate itself: every lock here is the slot counter.

#![allow(clippy::disallowed_types)] // tools/lint-allows.toml: the decode gate's slot counter, not router state

use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

/// `vision.py` 37: `threading.Semaphore(4)` - reads run outside the request
/// turn, and this bounds the decode's memory.
pub const DECODE_SLOTS: usize = 4;

/// The free-slot counter and its waiters: one mutex guards the count, the
/// condvar wakes the oldest waiter on every release.
struct Gate {
    free: Mutex<usize>,
    turn: Condvar,
}

static GATE: OnceLock<Gate> = OnceLock::new();

fn gate() -> &'static Gate {
    GATE.get_or_init(|| Gate {
        free: Mutex::new(DECODE_SLOTS),
        turn: Condvar::new(),
    })
}

/// A mutex whose poison is recovered: a panicking decode must not close the
/// gate for every later request (the Python's semaphore cannot poison).
fn unlock(m: &Mutex<usize>) -> MutexGuard<'_, usize> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A held decode slot, released on `Drop` - completion-safe: an unwind runs
/// the `Drop`, so a panicking convert cannot leak the slot.
pub struct DecodeSlot<'a>(&'a Gate);

impl Drop for DecodeSlot<'_> {
    fn drop(&mut self) {
        let mut free = unlock(&self.0.free);
        *free += 1;
        self.0.turn.notify_one();
    }
}

/// Run `f` holding one of the [`DECODE_SLOTS`] decode slots, blocking while
/// all are taken (`vision.py` 361-362: `with _decodes: return
/// Vision._converted(data)`). The slot is released when `f` returns or
/// panics.
pub fn with_decode_slot<T>(f: impl FnOnce() -> T) -> T {
    let gate = gate();
    let slot = {
        let mut free = unlock(&gate.free);
        while *free == 0 {
            free = gate.turn.wait(free).unwrap_or_else(PoisonError::into_inner);
        }
        *free -= 1;
        DecodeSlot(gate)
    };
    let out = f();
    drop(slot);
    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn the_gate_holds_at_most_the_configured_slots() {
        // Six threads race for the four slots: the high-water mark of held
        // slots never passes DECODE_SLOTS, and every slot comes back.
        let held = Arc::new(AtomicUsize::new(0));
        let high = Arc::new(AtomicUsize::new(0));
        let threads: Vec<_> = (0..6)
            .map(|_| {
                let (held, high) = (held.clone(), high.clone());
                std::thread::spawn(move || {
                    for _ in 0..20 {
                        with_decode_slot(|| {
                            let now = held.fetch_add(1, Ordering::SeqCst) + 1;
                            high.fetch_max(now, Ordering::SeqCst);
                            std::thread::sleep(std::time::Duration::from_micros(200));
                            held.fetch_sub(1, Ordering::SeqCst);
                        });
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert!(high.load(Ordering::SeqCst) <= DECODE_SLOTS);
        // All slots are free again: four acquisitions in a row never block.
        for _ in 0..DECODE_SLOTS {
            with_decode_slot(|| {});
        }
    }

    #[test]
    fn a_panicking_convert_releases_its_slot() {
        // The guard's Drop runs on the unwind: the slot is back.
        let result = std::panic::catch_unwind(|| {
            with_decode_slot(|| panic!("the convert failed"));
        });
        assert!(result.is_err());
        with_decode_slot(|| {}); // would block forever if the slot leaked
    }
}
