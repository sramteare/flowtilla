//! `Drop` for `BasaltBackend` (fix run fa4, H1): a dropped backend ends its
//! engine. It lives here, not in [`life`](super::life), because that file had
//! already spent its 400-line budget (the 400-line rule split).
//!
//! A Rust value that owns a process must end it when it is dropped. Python
//! never leaves an engine without an owner: its ends are `close` - "End the
//! engine: QUIT, then terminate, then kill" (basalt @ 0db0a4faa,
//! serve/engine/process.py P2192-2213) - and `discard` (P691-702), and the
//! child dies with the router anyway (the lifeline). The owner thread's
//! `Disconnected` arm (owner.rs) cannot make that promise: the pump thread
//! ([`start`](super::start)) and the session task's door
//! ([`session_run`](super::session_run)) each keep a `Sender<Command>` too, so
//! the sender going away is not the moment the backend is dropped - without
//! this `Drop` the child outlives its backend unowned, holding its GPU memory
//! until the router process exits.
//!
//! `Drop` cannot await, so the end is the same fire-and-forget
//! [`Command::Stop`](super::owner::Command::Stop) the owner already serves
//! (the full QUIT ladder, no silent note) through a throwaway reply channel:
//! the owner thread runs the ladder on its own thread and publishes the
//! `Exited`. This thread never blocks and spawns no runtime. A backend whose
//! owner is already gone fails the send - there is nothing left to stop.

use super::life::BasaltBackend;
use super::owner_send;

impl Drop for BasaltBackend {
    fn drop(&mut self) {
        if let Some(tx) = self.commands() {
            owner_send::stop_now(&tx);
        }
        // Phase 4: the sidecar encoder goes with the backend. The session task
        // may hold an `Arc` clone of it, so its own `Drop` (which ends the
        // process once the LAST `Arc` goes) is not enough here: the backend's
        // end must not wait for the task to notice. `end` is best effort and
        // quick (QUIT, then the kill), and the encoded images stay cached.
        self.sidecar_end();
    }
}
