//! The claim guards of the [`BasaltBackend`] sleep family, the fix run fe2 item 2
//! (c NEW-2): every claim of the [`sleep_book`] state (`claim_sleep`, `claim_wake`,
//! `claim_end`) hands back one of these, so a future dropped mid-await - the router's
//! op timeout drops it, a `CatchPanic` unwinds it - cannot leave the book stuck in an
//! in-progress state. Python needs no such guard: its `sleep`/`wake`/`discard`/`close`
//! run inside `with self.sleep_lock:` in the calling thread
//! (`basalt @ 0db0a4faa, serve/engine/process.py` P793, P812, P694, P2196), so a caller
//! that never returns holds the lock and takes the engine down with its own process -
//! the state is never left "half done" while the server goes on serving.
//!
//! And a control command whose answer is never read RETIRES the engine there:
//! `_vram_command` retires on the timeout (P848) and past its deadline (P863-865), so
//! an abandoned sleep or wake has no idea what its engine is doing and must end it.
//! That is what an armed guard's `Drop` does, fire-and-forget through
//! [`owner_send::kill_silent`] (it publishes `Exited` on the owner thread; `Drop` cannot
//! await, spawn or block).
//!
//! This lives beside - not inside - [`sleep_book`] so the module edge stays one way
//! (`sleep_claim -> sleep_book`): the guard is made by the free [`claim`] function of
//! this module, never by a method of `SuspendBook` written here, because an inherent
//! `impl` of a foreign-to-the-module type would give `sleep_book` an edge back.
//!
//! [`BasaltBackend`]: super::life::BasaltBackend

use std::sync::mpsc::Sender;

use super::owner::Command;
use super::owner_send;
use super::sleep_book::{SuspendBook, SuspendState};

/// Where a claim lands when nothing was sent and the future never came back:
/// `Awake` for a sleep claim (nothing was touched yet, or the engine is as it
/// was), `Asleep` for a wake claim and for an end claim (the engine still
/// sleeps - and a later evict/close sees `Asleep` and ends it with the bare kill).
pub(super) struct ClaimGuard<'a> {
    /// The book this claim moved.
    book: &'a SuspendBook,
    /// Where a drop with nothing sent puts the book.
    landing: SuspendState,
    /// The armed end: the owner thread's door and the note the kill carries,
    /// set by [`ClaimGuard::arm_end`] before the first control command goes out.
    end: Option<(Sender<Command>, String)>,
    /// Whether the claimed code reached a normal way out (`finish`): then the
    /// drop owes nothing.
    done: bool,
}

impl ClaimGuard<'_> {
    /// Arms the end: from here on a drop ENDS the engine. Call it right before
    /// the first control command goes out (before `ctl("SLEEP")` of
    /// `sleep_claimed`, before `driver.resume` of `wake_engine`): Python retires an
    /// engine whose control command got no answer (P848, P863-865), and a dropped
    /// future never reads that answer, so the engine's state is unknown and it must
    /// be ended. `note` names the abandoned operation.
    pub(super) fn arm_end(&mut self, tx: Sender<Command>, note: String) {
        self.end = Some((tx, note));
    }

    /// Where a drop lands now: the end claim of `close` arms nothing (the kill is
    /// already with the owner thread) but becomes an `Awake` landing once the
    /// process runs again unfrozen.
    pub(super) fn set_landing(&mut self, landing: SuspendState) {
        self.landing = landing;
    }

    /// The claimed code reached its way out: publish `state` and disarm, so the
    /// drop owes nothing. `Awake` lands the fresh book of a process that is gone
    /// or runs again (the parked footprint cleared), as `reset_for_spawn` does.
    pub(super) fn finish(&mut self, state: SuspendState) {
        self.done = true;
        land(self.book, state);
    }
}

impl Drop for ClaimGuard<'_> {
    /// The abandoned claim: never block, never spawn, never await. An armed one
    /// ends the engine where it stands and lands `Asleep` (requests stay refused
    /// with `Asleep`; a later evict or close sees `Asleep` and runs the bare kill,
    /// which finds it `Exited`); an unarmed one publishes its landing.
    fn drop(&mut self) {
        if self.done {
            return;
        }
        self.done = true;
        if let Some((tx, note)) = self.end.take() {
            owner_send::kill_silent(&tx, note);
            land(self.book, SuspendState::Asleep);
            return;
        }
        land(self.book, self.landing);
    }
}

/// One landing of the book: `Awake` is the whole fresh book (the parked
/// footprint goes with the process it measured), every other state is published
/// as it stands.
fn land(book: &SuspendBook, state: SuspendState) {
    if state == SuspendState::Awake {
        book.reset_for_spawn();
    } else {
        book.publish(state);
    }
}

/// The guard of a claim that just succeeded, made right after it: `landing`
/// is where a drop with nothing sent puts the book - `Awake` for
/// `SuspendBook::claim_sleep`, `Asleep` for `SuspendBook::claim_wake` and for
/// `SuspendBook::claim_end`.
///
/// A free function of THIS module rather than a method of `SuspendBook`: an
/// inherent `impl SuspendBook` written here gives the module graph an edge out of
/// `sleep_book` (the type the impl is for) into this module, which with this
/// module's own edge back is the module cycle the `cycles` gate refuses (the fix
/// run fe2 brief named this case).
pub(super) fn claim(book: &SuspendBook, landing: SuspendState) -> ClaimGuard<'_> {
    ClaimGuard {
        book,
        landing,
        end: None,
        done: false,
    }
}

#[cfg(test)]
mod tests {
    use crate::backend::Parked;
    use crate::basalt::backend::sleep_book::{SleepClaim, WakeClaim};

    use super::*;

    /// Fix run fe2 c NEW-2: a sleep claim whose future was dropped before any
    /// control command went out lands back on the awake book - `generate` runs
    /// again and no later sleep, wake, evict or close waits in `wait_settled` for
    /// a `GoingToSleep` that would never end.
    #[test]
    fn a_dropped_sleep_guard_publishes_awake() {
        let book = SuspendBook::default();
        assert!(matches!(book.claim_sleep(), SleepClaim::Claimed), "claimed");
        {
            let _guard = claim(&book, SuspendState::Awake);
            assert!(!book.accepts_requests(), "the claim holds requests back");
        }
        assert_eq!(book.state(), SuspendState::Awake, "the drop lands the book awake");
        assert!(book.accepts_requests(), "and the engine takes requests again");
    }

    /// The wake claim's landing is `Asleep`: the abandoned wake touched nothing,
    /// so the engine still sleeps and keeps its parked footprint.
    #[test]
    fn a_dropped_wake_guard_publishes_asleep() {
        let book = SuspendBook::default();
        book.asleep
            .send(Some(Parked {
                ram_mib: Some(10),
                footprint_mib: vec![(0, 900)],
            }))
            .ok();
        book.publish(SuspendState::Asleep);
        assert!(matches!(book.claim_wake(), WakeClaim::Claimed), "claimed");
        drop(claim(&book, SuspendState::Asleep));
        assert_eq!(book.state(), SuspendState::Asleep, "the drop lands the book asleep");
        assert!(
            book.asleep.borrow().is_some(),
            "the parked footprint of the still-suspended engine stays"
        );
    }

    /// `finish` publishes and disarms: the drop after it must not move the book
    /// back to the landing. An `Awake` finish is the fresh book (footprint cleared).
    #[test]
    fn finish_publishes_and_disarms() {
        let book = SuspendBook::default();
        assert!(matches!(book.claim_sleep(), SleepClaim::Claimed), "claimed");
        let mut guard = claim(&book, SuspendState::Awake);
        guard.finish(SuspendState::Asleep);
        assert_eq!(book.state(), SuspendState::Asleep, "the finish landed the sleep");
        drop(guard);
        assert_eq!(book.state(), SuspendState::Asleep, "the disarmed drop changes nothing");

        book.asleep
            .send(Some(Parked {
                ram_mib: Some(10),
                footprint_mib: vec![(0, 900)],
            }))
            .ok();
        let mut ended = claim(&book, SuspendState::Asleep);
        ended.finish(SuspendState::Awake);
        assert_eq!(book.state(), SuspendState::Awake, "an `Awake` finish wakes");
        assert!(
            book.asleep.borrow().is_none(),
            "and clears the footprint of the process that is gone"
        );
    }

    /// An armed guard's drop is the fire-and-forget BARE KILL with the note of the
    /// abandoned operation, and the book lands `Asleep` for the later evict/close.
    #[test]
    fn a_dropped_armed_guard_ends_the_engine() {
        let book = SuspendBook::default();
        assert!(matches!(book.claim_sleep(), SleepClaim::Claimed), "claimed");
        let (tx, seen) = std::sync::mpsc::channel::<Command>();
        let mut guard = claim(&book, SuspendState::Awake);
        guard.arm_end(tx, "the sleep was abandoned before the engine answered".to_string());
        drop(guard);
        let got = match seen.try_recv() {
            Ok(got) => got,
            Err(nothing) => panic!("the drop sent the owner its end: {nothing}"),
        };
        let Command::Stop { bare, silent, .. } = got else {
            panic!("the guard owes the BARE KILL of the abandoned sleep, nothing else");
        };
        assert!(bare, "a frozen engine is ended with the BARE KILL, never QUIT/TERM");
        assert!(
            silent.as_deref() == Some("the sleep was abandoned before the engine answered"),
            "the silent note says why the engine is gone: {silent:?}"
        );
        assert_eq!(book.state(), SuspendState::Asleep, "the book lands asleep");
        assert!(!book.accepts_requests(), "and still refuses requests");
    }

    /// The armed end is not owed once the claimed code reached its way out.
    #[test]
    fn a_finished_armed_guard_sends_nothing() {
        let book = SuspendBook::default();
        book.publish(SuspendState::Asleep);
        assert!(matches!(book.claim_wake(), WakeClaim::Claimed), "claimed");
        let (tx, seen) = std::sync::mpsc::channel::<Command>();
        let mut guard = claim(&book, SuspendState::Asleep);
        guard.arm_end(tx, "the wake was abandoned before the engine answered".to_string());
        guard.finish(SuspendState::Awake);
        drop(guard);
        assert!(
            seen.try_recv().is_err(),
            "the finished guard sends no kill: the wake answered its engine"
        );
        assert_eq!(book.state(), SuspendState::Awake, "and the wake landed awake");
    }
}
