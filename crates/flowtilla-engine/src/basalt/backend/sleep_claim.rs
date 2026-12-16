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
//! A claim whose work moves to a blocking thread (the driver's FFI, CC1 fix 2
//! MEDIUM 1) hands its landing to [`FfiLanding`] below: the book cannot settle
//! while the FFI is in flight - not by the dropped future, not by the task -
//! so no second sleep, wake or close can race a checkpoint or a restore, and
//! the shared `landed` flag keeps exactly one copy landing it.
//!
//! This lives beside - not inside - [`sleep_book`] so the module edge stays one way
//! (`sleep_claim -> sleep_book`): the guard is made by the free [`claim`] function of
//! this module, never by a method of `SuspendBook` written here, because an inherent
//! `impl` of a foreign-to-the-module type would give `sleep_book` an edge back.
//!
//! [`BasaltBackend`]: super::life::BasaltBackend

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;

use tokio::sync::{oneshot, watch};

use crate::backend::Parked;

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

    /// Hands the claim's landing to the world of an in-flight blocking driver
    /// call (CC1 fix 2 MEDIUM 1): the guard is spent - its drop owes nothing
    /// from here on - and the two [`FfiLanding`] copies, the task's and the
    /// async side's, carry the landing from here, each firing only in the case
    /// the other cannot.
    pub(super) fn hand_off(&mut self) -> (FfiLanding, FfiLanding) {
        self.done = true;
        let (state, asleep) = self.book.landing_handles();
        let landing = self.landing;
        let end = self.end.take();
        let answered = Arc::new(AtomicBool::new(false));
        let landed = Arc::new(AtomicBool::new(false));
        (
            FfiLanding {
                state: state.clone(),
                asleep: asleep.clone(),
                end: end.clone(),
                landing,
                answered: Arc::clone(&answered),
                landed: Arc::clone(&landed),
                side: Side::Task,
                done: false,
            },
            FfiLanding {
                state,
                asleep,
                end,
                landing,
                answered,
                landed,
                side: Side::Async,
                done: false,
            },
        )
    }

    /// Whether the claim's landing left the guard ([`ClaimGuard::hand_off`]): a
    /// spent guard owes nothing on drop, and the callers that land after a
    /// claim (the sleep family's way out) skip it then.
    pub(super) fn spent(&self) -> bool {
        self.done
    }
}

/// Which side of a hand-off holds this copy of the landing.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    /// The copy that rides with the blocking driver call.
    Task,
    /// The copy that stays with the request's future.
    Async,
}

/// A claim's landing, out of the guard and into the world of an in-flight
/// blocking driver call (CC1 fix 2 MEDIUM 1): the blocking thread runs the FFI
/// while the async side keeps the request's future, and NEITHER may settle the
/// book while the other still holds the claim - so no resume can ever race an
/// abandoned suspend, and no second sleep, wake or close can start on an engine
/// whose checkpoint or restore is still in flight.
///
/// Two copies leave [`ClaimGuard::hand_off`], from the same cloned handles:
/// - the TASK copy rides with the call: [`FfiLanding::answer`] marks the FFI
///   over, hands the answer to the async side while it is still there, and
///   lands the book as the abandoned claim would when the answer has no
///   taker.
/// - the ASYNC copy stays with the request's future: [`FfiLanding::settle`] is
///   its way out (the guard's `finish`), and its `Drop` fires only once the
///   FFI has answered - a drop MID-call leaves the book in progress and the
///   task copy owns the landing; a drop after the answer ends the engine as
///   the armed guard always did. A task that dies without answering is the
///   async side's join-error arm to land (its FFI call is panic-free by the
///   workspace's `unwrap_used`/`expect_used` denies).
///
/// The shared `landed` flag keeps the landing single: whichever copy fires
/// first wins, the other stands down - so the concurrent drop of both sides
/// mid-answer can never double the kill. No locks: the flags are atomics and
/// the publishes are `watch` sends.
pub(super) struct FfiLanding {
    state: watch::Sender<SuspendState>,
    asleep: watch::Sender<Option<Parked>>,
    end: Option<(Sender<Command>, String)>,
    landing: SuspendState,
    /// Set by [`FfiLanding::answer`] before the answer goes out: the FFI is
    /// over, and the async copy's drop may now settle.
    answered: Arc<AtomicBool>,
    /// Set by the first copy to land or settle: the landing is single.
    landed: Arc<AtomicBool>,
    side: Side,
    /// Whether this copy has answered, settled or landed (then its drop owes
    /// nothing).
    done: bool,
}

impl FfiLanding {
    /// The blocking task's answer path: mark the FFI over, hand the answer to
    /// the async side while it is still there, and land the book as the
    /// abandoned claim would when it is not.
    pub(super) fn answer(&mut self, why: Option<String>, tx: oneshot::Sender<Option<String>>) {
        self.answered.store(true, Ordering::SeqCst);
        if tx.send(why).is_err() {
            self.land_abandoned();
            return;
        }
        self.done = true;
    }

    /// The async side reached its way out with the answer: the armed end is
    /// owed nothing - publish `state` (the guard's `finish`).
    pub(super) fn settle(&mut self, state: SuspendState) {
        self.done = true;
        if self.landed.swap(true, Ordering::SeqCst) {
            return;
        }
        publish(&self.asleep, &self.state, state);
    }

    /// Where a drop lands now: the caller changed the landing before the FFI
    /// answered (the close's ladder sets `Awake` once the process runs again
    /// unfrozen).
    pub(super) fn set_landing(&mut self, landing: SuspendState) {
        self.landing = landing;
    }

    /// Land the book as the abandoned claim would: armed, the BARE KILL with
    /// its note and `Asleep` (requests stay refused; a later evict or close
    /// sees `Asleep` and runs the bare kill again); unarmed, the landing. The
    /// guard's `Drop`, on the copy that owns it - and single through the
    /// shared `landed` flag.
    pub(super) fn land_abandoned(&mut self) {
        self.done = true;
        if self.landed.swap(true, Ordering::SeqCst) {
            return;
        }
        if let Some((tx, note)) = self.end.take() {
            owner_send::kill_silent(&tx, note);
            publish(&self.asleep, &self.state, SuspendState::Asleep);
            return;
        }
        publish(&self.asleep, &self.state, self.landing);
    }
}

impl Drop for FfiLanding {
    fn drop(&mut self) {
        // The async copy, dropped after the answer: the request is gone,
        // nobody else will settle, and the claim lands as the abandoned one
        // would. MID-call the async copy's drop owes nothing: the task copy
        // owns the landing then (it lands when its answer has no taker), and
        // the book stays in progress for everyone waiting it out. The task
        // copy never lands on its own drop: a task that dies without
        // answering is covered by the async side's join-error arm while that
        // side lives - and a world where both are gone is a runtime going
        // down with it, where nothing can act on the book any more.
        if self.side == Side::Async && !self.done && self.answered.load(Ordering::SeqCst) {
            self.land_abandoned();
        }
    }
}

/// One landing through the hand-off's cloned handles: `Awake` is the whole
/// fresh book (the parked footprint goes with the process it measured), every
/// other state is published as it stands - [`land`] on handles instead of the
/// book.
fn publish(asleep: &watch::Sender<Option<Parked>>, state: &watch::Sender<SuspendState>, landing: SuspendState) {
    if landing == SuspendState::Awake {
        asleep.send(None).ok();
        state.send(SuspendState::Awake).ok();
    } else {
        state.send(landing).ok();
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

    /// CC1 fix 2 MEDIUM 1: a hand-off whose both copies drop before the FFI
    /// answers leaves the book IN PROGRESS - the task copy owns the landing
    /// while the call is in flight, and a second sleep, wake or close waits
    /// it out instead of racing a checkpoint or a restore.
    #[test]
    fn a_hand_off_dropped_before_the_answer_leaves_the_book_in_progress() {
        let book = SuspendBook::default();
        assert!(matches!(book.claim_sleep(), SleepClaim::Claimed), "claimed");
        let (task, async_copy) = {
            let mut guard = claim(&book, SuspendState::Awake);
            guard.hand_off()
        };
        drop(task);
        drop(async_copy);
        assert_eq!(book.state(), SuspendState::GoingToSleep, "the book stays in progress");
        assert!(!book.accepts_requests(), "and keeps requests back");
        assert!(
            matches!(book.claim_wake(), WakeClaim::InProgress),
            "a wake waits it out"
        );
    }

    /// The task copy lands the abandoned claim when its answer has no taker:
    /// armed, the BARE KILL with its note and `Asleep` - the landing the
    /// guard's drop gives, only after the FFI is over. The async copy,
    /// dropped after the answer, stands down: the landing is single.
    #[test]
    fn the_task_copy_lands_the_abandoned_claim_when_noone_takes_the_answer() {
        let book = SuspendBook::default();
        assert!(matches!(book.claim_sleep(), SleepClaim::Claimed), "claimed");
        let (tx, seen) = std::sync::mpsc::channel::<Command>();
        let mut guard = claim(&book, SuspendState::Awake);
        guard.arm_end(tx, "the sleep was abandoned".to_string());
        let (mut task, async_copy) = guard.hand_off();
        let (done_tx, done_rx) = oneshot::channel();
        drop(done_rx); // the async side is gone before the FFI answers
        task.answer(None, done_tx);
        drop(async_copy);
        let got = match seen.try_recv() {
            Ok(got) => got,
            Err(nothing) => panic!("the task copy sent the owner its end: {nothing}"),
        };
        assert!(matches!(got, Command::Stop { bare: true, .. }), "the BARE KILL fired");
        assert_eq!(book.state(), SuspendState::Asleep, "the book landed asleep");
        assert!(
            seen.try_recv().is_err(),
            "one landing, one kill: the second copy stood down"
        );
    }

    /// The async copy dropped AFTER the answer ends the engine as the armed
    /// guard always did; the settle is its way out, and the drop after a
    /// settle owes nothing.
    #[test]
    fn the_async_copy_lands_after_the_answer_or_settles_instead() {
        let book = SuspendBook::default();
        book.publish(SuspendState::Asleep);
        assert!(matches!(book.claim_wake(), WakeClaim::Claimed), "claimed");
        let (tx, seen) = std::sync::mpsc::channel::<Command>();
        let mut guard = claim(&book, SuspendState::Asleep);
        guard.arm_end(tx, "the wake was abandoned".to_string());
        let (mut task, async_copy) = guard.hand_off();
        let (done_tx, mut done_rx) = oneshot::channel();
        task.answer(None, done_tx);
        assert_eq!(done_rx.try_recv(), Ok(None), "the answer went out");
        drop(async_copy);
        assert!(
            matches!(seen.try_recv(), Ok(Command::Stop { bare: true, .. })),
            "the request gone after the answer ends the engine"
        );
        assert_eq!(book.state(), SuspendState::Asleep, "and the book landed asleep");
        drop(task);

        let book2 = SuspendBook::default();
        assert!(matches!(book2.claim_sleep(), SleepClaim::Claimed), "claimed");
        let (tx2, seen2) = std::sync::mpsc::channel::<Command>();
        let mut guard2 = claim(&book2, SuspendState::Awake);
        guard2.arm_end(tx2, "never owed".to_string());
        let (task2, mut async2) = guard2.hand_off();
        async2.settle(SuspendState::Asleep);
        assert_eq!(book2.state(), SuspendState::Asleep, "the settle landed the sleep");
        drop(async2);
        drop(task2);
        assert!(seen2.try_recv().is_err(), "the settled claim sends no kill");
        assert_eq!(
            book2.state(),
            SuspendState::Asleep,
            "and nothing moves after the settle"
        );
    }
}
