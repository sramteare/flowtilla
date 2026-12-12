//! The engine registry (LC5-F1, integrator decision 2026-12-10): the forced
//! stop and `KillTree` act on exactly the engine children the supervisor
//! spawned - not on the "direct child that leads its own process group"
//! guess - so (P1) a reparented or daemonized engine worker is never missed
//! and (P3) a non-engine child in its own group is never killed.
//!
//! Python: the forced stop is the close loop killing `s.engine.proc` for
//! every engine the server holds and `lifeline.reap()` ending whatever engine
//! the loop no longer holds (`serve/server.py:891-894, 897-899 @ basalt
//! 0db0a4faa`). The Python kills through the `Popen` handles it holds; the
//! Rust handles sit inside the backends, out of reach of the server's `main`,
//! so this registry is the bridge: [`spawn`](crate::process::spawn::spawn)
//! registers every engine it starts (a pin on the leader and the member
//! snapshot), and the forced stop and `KillTree` kill through the registry
//! instead of walking `/proc`.
//!
//! # The owner thread (rule 1)
//!
//! No `Mutex`/`RwLock` (clippy.toml bans them): the registry is an owner
//! thread behind a `OnceLock<Sender<...>>`, exactly the
//! [`SPAWN_ANCHOR`](crate::process::spawn) pattern. The public calls send a
//! request over the channel and wait for the reply, bounded; the owner thread
//! owns the entries and the `closed` flag, so no lock guards them. The one
//! sender lives in [`REGISTRY`] for the whole process, so the owner's receive
//! loop never ends and its thread never exits (as with the spawn anchor,
//! review B2).
//!
//! # The kill set (rule 3)
//!
//! Per engine, a kill signals the same set its stop ladder's last rung does
//! ([`Supervised::rung`](crate::process::spawn::Supervised::rung) semantics,
//! review R3, R7): the leader by its pidfd, its group only while the group is
//! still the engine's (the leader still unreaped - see the gate below), and
//! every member whose start time still matches, by its own pidfd. `killed` counts an engine when a signal reached
//! a live process: a zombie leader alone is no kill, a zombie leader with a
//! live member killed IS a kill. A `pidfd_send_signal` to a zombie answers
//! `Ok` and reaches nothing, so the count is decided by a liveness reading
//! taken before the signal, not by the signal's answer.
//!
//! # The reap/kill gate (review M1, integrator decision 2026-12-10)
//!
//! A group signal or a signal by number names the leader's pid, which is the
//! engine's only while the leader is unreaped: once it is reaped the number
//! is free for reuse, and a stranger's group could hold it. A `Deregister`
//! sent after the reap would arrive too late for a kill already queued, so the
//! order is fixed by one gate instead, [`REAP_KILL_GATE`]: every call that can
//! reap an engine leader ([`gated_reap`]) takes it, reaps without blocking and
//! sets the engine's `reaped` flag before it lets go; the registry's
//! by-number and group signals ([`kill_entry`], the fallback's open by
//! number) take it, read the flag (or re-check the pid) and signal before
//! they let go. So a group signal can never follow the reap of that pid, with
//! no timeout and nothing left a zombie. Only non-blocking calls run under
//! the gate - a `try_wait`, a `/proc` read, a signal - so its hold time is
//! microseconds.
//!
//! # The spawn race and the close (rule 4)
//!
//! [`kill_all`] CLOSES the registry: an engine that registers after `kill_all`
//! began is killed at registration and the registration answers
//! [`RegistryClosed`], so [`spawn`](crate::process::spawn::spawn) returns an
//! error saying the server is stopping. No engine slips between the kill and
//! the close.
//!
//! # The fallback (rule 5)
//!
//! When the owner thread is unreachable - its channel gone, or the bound
//! expired - [`kill_all`] falls back to the engine leaders the supervisor
//! recorded at spawn and has not reaped (the gate's record, review round 3),
//! each re-checked to be this server's live child leading its own group with
//! the recorded start time, by pidfd - and puts every recorded leader it could
//! not signal in `refused`. A child that is no engine is never touched. It never silently does nothing. [`kill_engine`] in that case
//! answers [`NotRegistered`], never a guess.

use std::fs;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, OnceLock, PoisonError};
use std::time::Duration;

use rustix::fd::OwnedFd;
use rustix::process::Signal;

use crate::process::{signal, tree};

/// What a forced kill answered.
///
/// - `engines`: the engines acted on - the registry entries [`kill_all`]
///   drained, or the direct group-leader children the fallback walked.
/// - `killed`: the engines a signal reached a live process of (rule 3: a
///   zombie leader alone is no kill, a zombie leader with a live member
///   killed IS a kill).
/// - `refused`: the pids that refused the signal - in the registry path, the
///   leader or members the kernel would not signal; in the fallback, every
///   leader the fallback could not reach (gone, a zombie, or refused).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegistryKill {
    /// The engines acted on.
    pub engines: usize,
    /// The engines a signal reached a live process of.
    pub killed: usize,
    /// The pids that refused.
    pub refused: Vec<u32>,
}

/// [`kill_engine`] refused: the pid names no registered engine. The registry
/// answers this for a stranger, a gone pid, a pid the kernel recycled to a
/// stranger, and - rule 5 - for an unreachable owner: an error, never a guess.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NotRegistered;

impl std::fmt::Display for NotRegistered {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the engine registry holds no engine for this pid")
    }
}

impl std::error::Error for NotRegistered {}

/// The registration answer when [`kill_all`] has closed the registry (rule
/// 4): the engine was killed at registration, and the spawn answers the
/// server is stopping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RegistryClosed;

/// The reap/kill gate (see the module docs).
///
/// What it holds: the record of every engine leader the supervisor spawned
/// and has not reaped, as (pid, start time) - recorded at spawn
/// ([`record_leader`]) and dropped by the reap that frees the number
/// ([`gated_reap`]).
///
/// Why: a leader's reap and the registry's signals by its number (by pid, to
/// its group, a pidfd opened by number) must never interleave, or a signal
/// could follow the reap and reach whoever holds the number next. Keeping the
/// record under the reap's own lock keeps it exact: an entry is gone in the
/// same hold that frees its number (integrator decision, review round 3).
///
/// What runs under it, and nothing else (integrator condition): the record's
/// push, retain and lookup; a non-blocking `try_wait`; signals; and in the
/// rule-5 fallback, per recorded leader, a `pidfd_open` and single-file reads
/// of `/proc/<pid>/stat`. No directory walk, no group scan, no allocation-heavy
/// work: the `/proc` scans `kill_entry` needs run before it takes the gate, and
/// [`record_leader`] reads the start time before it does. Its hold time is
/// microseconds.
///
/// It is a std `Mutex`, against the workspace's lock ban (clippy.toml), by an
/// integrator-approved exception (tools/lint-allows.toml): the ban guards
/// ROUTER state owned by one task (plan §7), and this is process-table
/// ordering between the handle that reaps and the registry's owner thread
/// that signals - a channel cannot make "the reap" and "the signal" one step
/// without a timeout, and a timeout would leave a zombie or a race.
///
/// The record bounds the fallback to engines: a child the supervisor never
/// spawned, or a number that changed hands, is never touched.
#[allow(clippy::disallowed_types)] // tools/lint-allows.toml: process-table ordering, not router state
static REAP_KILL_GATE: std::sync::Mutex<Vec<(u32, u64)>> = std::sync::Mutex::new(Vec::new());

/// Records an engine leader the supervisor just spawned, with its start time,
/// for the rule-5 fallback - called by [`spawn`](crate::process::spawn::spawn)
/// while the child is certainly unreaped. A leader whose start time cannot be
/// read is not recorded: the fallback then leaves it alone (no guess).
pub(crate) fn record_leader(pid: u32) {
    if let Some((start, _)) = tree::identity(pid) {
        let mut leaders = REAP_KILL_GATE.lock().unwrap_or_else(PoisonError::into_inner);
        leaders.retain(|&(held, _)| held != pid);
        leaders.push((pid, start));
    }
}

/// The engine's "leader reaped" flag, shared by its handle (which sets it in
/// [`gated_reap`]) and its registry entry (which [`kill_entry`] reads under
/// the gate).
pub(crate) type Reaped = Arc<AtomicBool>;

/// Reaps the engine leader `pid` under the reap/kill gate: takes the gate, runs
/// the non-blocking `try_wait`, and - when it reaped or failed - drops the
/// leader from the fallback's record and sets `reaped` (or failed - a
/// failed `try_wait` means the child is no longer ours to wait for, so its
/// number is no longer the engine's either) before the gate is let go.
///
/// # Errors
/// The `try_wait`'s own error, unchanged.
pub(crate) fn gated_reap<T>(
    pid: u32,
    reaped: &AtomicBool,
    try_wait: impl FnOnce() -> io::Result<Option<T>>,
) -> io::Result<Option<T>> {
    let mut leaders = REAP_KILL_GATE.lock().unwrap_or_else(PoisonError::into_inner);
    let answer = try_wait();
    if !matches!(answer, Ok(None)) {
        reaped.store(true, Ordering::SeqCst);
        // The number is free from here: the fallback's record forgets it
        // under the same hold.
        leaders.retain(|&(held, _)| held != pid);
    }
    answer
}

/// One registered engine: the leader's pid, the pin opened for the registry
/// at spawn (a dup of the leader's pidfd, `None` when the kernel gave none),
/// the member snapshot the tree reads have harvested, and the leader's
/// "reaped" flag its handle sets under the gate.
struct Entry {
    pid: u32,
    pidfd: Option<OwnedFd>,
    members: Vec<tree::Member>,
    reaped: Reaped,
}

/// A request to the owner thread. Every request that answers carries a reply
/// channel; [`Request::Update`] and [`Request::Deregister`] are best-effort
/// (the spawn's cleanup ignores a send that fails).
enum Request {
    /// [`register`]: take the engine, or - closed - end it and answer
    /// [`RegistryClosed`].
    Register {
        pid: u32,
        pidfd: Option<OwnedFd>,
        members: Vec<tree::Member>,
        reaped: Reaped,
        reply: Sender<Result<(), RegistryClosed>>,
    },
    /// [`update`]: fold a fresh member snapshot into the entry.
    Update { pid: u32, members: Vec<tree::Member> },
    /// [`deregister`]: the engine is reaped or dropped; the entry goes.
    Deregister { pid: u32 },
    /// [`kill_all`]: close the registry, end every engine, answer the report.
    KillAll { reply: Sender<RegistryKill> },
    /// [`kill_engine`]: end one engine, answer whether a live process took
    /// the signal, or [`NotRegistered`].
    KillEngine {
        pid: u32,
        reply: Sender<Result<bool, NotRegistered>>,
    },
    /// [`kill_engine_then`]: end one engine and hand the answer to `done` on
    /// the owner thread - no caller waits (review M2: the router's actor
    /// loop must not block).
    KillEngineThen {
        pid: u32,
        done: Box<dyn FnOnce(Result<bool, NotRegistered>) + Send>,
    },
    /// [`live_leaders`]: the registered leaders' pids.
    LiveLeaders { reply: Sender<Vec<u32>> },
    /// The test-only hook ([`drop_registry_owner_for_test`]): acknowledge,
    /// then end the receive loop so the channel is gone (rule 5).
    Halt { ack: Sender<()> },
}

/// The anchor's request channel, or the error of the thread that never
/// started. Held for the whole process, so the owner's receive loop never
/// ends and its thread never exits (the [`SPAWN_ANCHOR`] pattern, review B2).
static REGISTRY: OnceLock<Result<Sender<Request>, io::Error>> = OnceLock::new();

/// Starts the owner: one named thread, blocked on its request channel for the
/// lifetime of the process.
fn start_owner() -> Result<Sender<Request>, io::Error> {
    let (sender, requests) = mpsc::channel::<Request>();
    std::thread::Builder::new()
        .name("flowtilla-registry".to_string())
        .spawn(move || owner(requests))
        .map_err(|e| io::Error::other(format!("the registry owner thread could not start: {e}")))?;
    Ok(sender)
}

/// The owner thread: the entries and the `closed` flag live here, on the one
/// thread that lives as long as the process, so no lock guards them (rule
/// 1). The loop ends only when every sender is gone - and the one sender lives
/// in [`REGISTRY`] - or when the test-only hook sends [`Request::Halt`].
fn owner(requests: Receiver<Request>) {
    let mut entries: Vec<Entry> = Vec::new();
    let mut closed = false;
    for request in requests {
        match request {
            Request::Register {
                pid,
                pidfd,
                members,
                reaped,
                reply,
            } => {
                let entry = Entry {
                    pid,
                    pidfd,
                    members,
                    reaped,
                };
                if closed {
                    // Rule 4: an engine that registers after `kill_all` began
                    // is SIGKILLed at registration and the registration answers
                    // so. The entry is never held: it is ended now.
                    let _ = kill_entry(&entry);
                    let _ = reply.send(Err(RegistryClosed));
                } else {
                    entries.retain(|held| held.pid != pid);
                    entries.push(entry);
                    let _ = reply.send(Ok(()));
                }
            }
            Request::Update { pid, members } => {
                if let Some(entry) = entries.iter_mut().find(|entry| entry.pid == pid) {
                    entry.members = merge_members(&entry.members, &members);
                }
            }
            Request::Deregister { pid } => {
                entries.retain(|entry| entry.pid != pid);
            }
            Request::KillAll { reply } => {
                // Rule 4: `kill_all` CLOSES the registry. From here on a
                // registration is ended at registration, so no engine slips
                // between the kill and the close.
                closed = true;
                let mut report = RegistryKill {
                    engines: entries.len(),
                    killed: 0,
                    refused: Vec::new(),
                };
                for entry in entries.drain(..) {
                    let (killed, refused) = kill_entry(&entry);
                    report.killed += usize::from(killed);
                    report.refused.extend(refused);
                }
                let _ = reply.send(report);
            }
            Request::KillEngine { pid, reply } => {
                // The entry is kept: the engine's handle still owns its
                // registration (reap and Drop deregister), and a second kill
                // of the same engine answers `Ok(false)` - nothing live left.
                match entries.iter().find(|entry| entry.pid == pid) {
                    Some(entry) => {
                        let (killed, _refused) = kill_entry(entry);
                        let _ = reply.send(Ok(killed));
                    }
                    None => {
                        let _ = reply.send(Err(NotRegistered));
                    }
                }
            }
            Request::KillEngineThen { pid, done } => {
                let answer = entries
                    .iter()
                    .find(|entry| entry.pid == pid)
                    .map_or(Err(NotRegistered), |entry| Ok(kill_entry(entry).0));
                done(answer);
            }
            Request::LiveLeaders { reply } => {
                let leaders: Vec<u32> = entries.iter().map(|entry| entry.pid).collect();
                let _ = reply.send(leaders);
            }
            Request::Halt { ack } => {
                let _ = ack.send(());
                break;
            }
        }
    }
    // The owner exits: the receiver drops, every later send fails, and the
    // public calls fall back (rule 5).
}

/// The owner's request channel, starting the owner thread on first use.
///
/// # Errors
/// The owner thread could not be started. The answer is cached with the
/// channel (as with the spawn anchor): every later call finds the same.
fn owner_sender() -> Result<&'static Sender<Request>, io::Error> {
    REGISTRY
        .get_or_init(start_owner)
        .as_ref()
        .map_err(|e| io::Error::other(e.to_string()))
}

/// Sends `make` (built around a fresh reply channel) and waits for the answer
/// up to `bound`. `Err` is the owner unreachable: the channel is gone, or the
/// bound expired (rule 5).
fn ask<T>(bound: Duration, make: impl FnOnce(Sender<T>) -> Request) -> Result<T, Unreachable> {
    let sender = owner_sender().map_err(|_| Unreachable)?;
    let (reply, answered) = mpsc::channel();
    sender.send(make(reply)).map_err(|_| Unreachable)?;
    answered.recv_timeout(bound).map_err(|_| Unreachable)
}

/// The owner is unreachable: its channel is gone, or the bound expired.
struct Unreachable;

/// Ends every engine the supervisor spawned: the forced stop and the reap
/// pass go through here (rule 6). The registry is CLOSED by the call (rule
/// 4); an engine that registers after this began is ended at registration.
///
/// When the owner is unreachable - its channel gone, or `bound` expired - the
/// leaders the registry can no longer answer are fallen back to (rule 5): this
/// server's direct children that lead their own process group, by pidfd, with
/// every leader the fallback could not reach in `refused`. It never silently
/// does nothing.
#[must_use]
pub fn kill_all(bound: Duration) -> RegistryKill {
    match ask(bound, |reply| Request::KillAll { reply }) {
        Ok(report) => report,
        Err(Unreachable) => fallback_kill_all(),
    }
}

/// Ends one engine by its leader's pid: `Ok(true)` when a signal reached a
/// live process of it, `Ok(false)` when the engine is registered but nothing
/// live is left (a zombie leader alone, rule 3), and [`NotRegistered`] when
/// the pid names no registered engine - a stranger, a gone pid, a recycled
/// number, or an unreachable owner (rule 5: an error, never a guess).
///
/// # Errors
/// [`NotRegistered`]: the pid names no registered engine, or the owner thread
/// is unreachable and the registry cannot confirm it (rule 5).
pub fn kill_engine(pid: u32, bound: Duration) -> Result<bool, NotRegistered> {
    match ask(bound, |reply| Request::KillEngine { pid, reply }) {
        Ok(answer) => answer,
        Err(Unreachable) => Err(NotRegistered),
    }
}

/// [`kill_engine`] without a wait (review M2): the request goes to the owner
/// thread and the call returns at once; `done` runs on the owner thread with
/// the same answer [`kill_engine`] gives. The router's actor loop kills
/// through this, so it is never held by the registry. An owner that cannot be
/// reached runs `done(Err(NotRegistered))` at once, on the caller's thread.
pub fn kill_engine_then(pid: u32, done: Box<dyn FnOnce(Result<bool, NotRegistered>) + Send>) {
    let Ok(sender) = owner_sender() else {
        done(Err(NotRegistered));
        return;
    };
    if let Err(mpsc::SendError(Request::KillEngineThen { done, .. })) =
        sender.send(Request::KillEngineThen { pid, done })
    {
        done(Err(NotRegistered));
    }
}

/// The leaders the registry holds: the engines the supervisor spawned and has
/// not reaped or dropped. `None` when the owner is unreachable - the registry's
/// absence is no guess about liveness, and a caller that must tell a registered
/// leader from a stranger (the orphan sweep) ends nothing rather than treat
/// every leader as gone.
#[must_use]
pub fn live_leaders() -> Option<Vec<u32>> {
    ask(OWNER_BOUND, |reply| Request::LiveLeaders { reply }).ok()
}

/// The bound [`live_leaders`] waits with: it takes no bound of its own, and
/// the owner answers in microseconds, so a second stands in for one that
/// never answers.
const OWNER_BOUND: Duration = Duration::from_secs(2);

/// [`register`], called by [`spawn`](crate::process::spawn::spawn) BEFORE it
/// returns to its caller (rule 2): the registry takes a dup of the leader
/// pin and the member snapshot. A `RegistryClosed` answer is rule 4's:
/// a `kill_all` has closed the registry, the engine was killed at
/// registration, and the spawn answers the server is stopping. An unreachable
/// owner answers `Ok` - the engine is running and the registry's absence
/// leaves [`kill_all`] to its fallback.
pub(crate) fn register(
    pid: u32,
    pidfd: Option<OwnedFd>,
    members: Vec<tree::Member>,
    reaped: Reaped,
) -> Result<(), RegistryClosed> {
    let Ok(sender) = owner_sender() else { return Ok(()) };
    let (reply, answered) = mpsc::channel();
    if sender
        .send(Request::Register {
            pid,
            pidfd,
            members,
            reaped,
            reply,
        })
        .is_err()
    {
        return Ok(());
    }
    // Bounded (rule 1, review L2): an owner that does not answer within the
    // bound leaves the engine running and unregistered, and `kill_all` falls
    // back to it (rule 5) - the spawn is never held past the bound.
    match answered.recv_timeout(OWNER_BOUND) {
        // Rule 4: a `kill_all` has closed the registry - the engine was
        // killed at registration and the spawn answers the server is
        // stopping.
        Ok(Err(RegistryClosed)) => Err(RegistryClosed),
        // Registered - the owner holds the engine - or the owner went away
        // between the send and the answer: the engine is running and
        // unregistered, the best effort stands, and `kill_all` falls back
        // to it (rule 5).
        Ok(Ok(())) | Err(_) => Ok(()),
    }
}

/// [`update`], called by the tree merge (rule 2): the registry's copy of the
/// tree follows the handle's. Best-effort - an unreachable owner leaves the
/// registry to its fallback.
pub(crate) fn update(pid: u32, members: Vec<tree::Member>) {
    if let Ok(sender) = owner_sender() {
        let _ = sender.send(Request::Update { pid, members });
    }
}

/// [`deregister`], called by [`reap`](crate::process::spawn::Supervised::reap)
/// and [`Drop`](crate::process::spawn::Supervised::drop) (rule 2): the engine
/// is reaped or dropped, the entry goes, and it leaves [`live_leaders`].
/// Best-effort, as [`update`].
pub(crate) fn deregister(pid: u32) {
    if let Ok(sender) = owner_sender() {
        let _ = sender.send(Request::Deregister { pid });
    }
}

/// The test-only hook (rule 5's "its channel gone"): ends the owner thread's
/// receive loop, so its channel is gone and every later registry call finds
/// the owner unreachable and falls back. PRODUCTION CODE MUST NEVER CALL THIS:
/// it disables the registry for the rest of the process. It exists so a test
/// can drive the fallback without a `Mutex` or a feature gate the crate does
/// not have (`#[cfg(test)]` does not reach an integration test, and the crate
/// carries no test feature).
#[doc(hidden)]
pub fn drop_registry_owner_for_test() {
    if let Ok(sender) = owner_sender() {
        let (ack, answered) = mpsc::channel();
        if sender.send(Request::Halt { ack }).is_ok() {
            let _ = answered.recv_timeout(OWNER_BOUND);
        }
    }
}

/// Folds a fresh member snapshot into the entry's, as the handle's merge does:
/// a member the fresh read did not return stays (a recycled pid is a different
/// [`tree::Member`]), and a member gone for good leaves (review F3-1: the
/// snapshot must not pin a descriptor for a process that is gone).
fn merge_members(existing: &[tree::Member], more: &[tree::Member]) -> Vec<tree::Member> {
    let mut merged = existing.to_vec();
    for member in more {
        if !merged.contains(member) {
            merged.push(member.clone());
        }
    }
    merged.retain(|member| !tree::gone_for_good(member));
    merged
}

/// One engine's kill: the same set its stop ladder's last rung signals
/// ([`signal::rung`] semantics, review R3, R7), signal by signal so the count
/// knows which LIVE process each signal reached. Answers `(killed, refused)`:
/// `killed` is true when a signal reached a live process (rule 3), `refused`
/// the pids the kernel would not signal.
fn kill_entry(entry: &Entry) -> (bool, Vec<u32>) {
    let mut killed = false;
    let mut refused: Vec<u32> = Vec::new();
    // The liveness pre-reads run BEFORE the gate (they scan `/proc`): they
    // only decide the count - a signal that reaches nothing live is no kill.
    let leader_live = leader_is_live(entry.pid);
    let group_live = group_holds_live(entry.pid);
    // The leader and its group are signalled under the reap/kill gate (review
    // M1): the handle sets `reaped` under the same gate when it reaps the
    // leader, so the number is still the engine's exactly while the flag is
    // clear. Once it is set, nothing is sent by the number - the leader by its
    // pidfd only (a pidfd never names a reused process), the group not at all.
    // Each signal answers `None` when it was not sent (the leader reaped and
    // nothing may go by its number), else whether the kernel took it: a signal
    // not sent is neither a kill nor a refusal.
    let (leader_sent, group_sent) = {
        let _gate = REAP_KILL_GATE.lock().unwrap_or_else(PoisonError::into_inner);
        let reaped = entry.reaped.load(Ordering::SeqCst);
        let leader_sent = match &entry.pidfd {
            Some(pidfd) => Some(signal::to_pidfd(pidfd, Signal::KILL).is_ok()),
            None if reaped => None,
            None => Some(signal::to_process(entry.pid, Signal::KILL).is_ok()),
        };
        let group_sent = (!reaped).then(|| signal::to_group(entry.pid, Signal::KILL).is_ok());
        (leader_sent, group_sent)
    };
    if leader_live && leader_sent == Some(true) {
        killed = true;
    }
    if leader_sent == Some(false) {
        refused.push(entry.pid);
    }
    if group_live && group_sent == Some(true) {
        killed = true;
    }
    if group_sent == Some(false) && !refused.contains(&entry.pid) {
        refused.push(entry.pid);
    }
    // Every snapshot member whose start time still matches, by its own pidfd
    // when it has one (review F3): a worker that left the group with `setsid`
    // is reached only this way.
    for member in &entry.members {
        // The leader itself is in the snapshot (the tree read starts at its
        // root), but only the gated, flag-checked send above may signal it -
        // by number after its reap would reach a stranger (review round 3).
        if member.pid == entry.pid || !member.still_there() {
            continue;
        }
        let ok = match &member.pidfd {
            Some(pidfd) => signal::to_pidfd(pidfd, Signal::KILL).is_ok(),
            None => signal::to_process(member.pid, Signal::KILL).is_ok(),
        };
        if ok {
            killed = true;
        }
        if !ok && !refused.contains(&member.pid) {
            refused.push(member.pid);
        }
    }
    (killed, refused)
}

/// True while `pid` names a live process: its `/proc` entry is there and its
/// state is not `Z` (a zombie has already exited and holds nothing - review
/// E1). A read that fails answers `false`: no evidence of life.
fn leader_is_live(pid: u32) -> bool {
    read_stat(pid).is_some_and(|stat| tree::alive_in(pid, &stat))
}

/// The live members of `pid`'s process group, read from `/proc` - the shape of
/// [`group_holds_members`](crate::process::spawn)'s exit scan, kept here so the
/// registry's count knows whether a group `KILL` reached a live process. A
/// process whose `/proc` line cannot be read is skipped; the leader itself is
/// not a member of its own group scan.
fn group_holds_live(pid: u32) -> bool {
    let Ok(entries) = fs::read_dir("/proc") else {
        return false;
    };
    for entry in entries.flatten() {
        let Ok(entry_pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        if entry_pid == pid {
            continue;
        }
        let Ok(stat) = fs::read_to_string(entry.path().join("stat")) else {
            continue;
        };
        let Some((_, group)) = tree::parse_identity(&stat) else {
            continue;
        };
        if group == pid && tree::alive_in(entry_pid, &stat) {
            return true;
        }
    }
    false
}

/// One process's `/proc/<pid>/stat` line, `None` when the process is gone or
/// the file cannot be read.
fn read_stat(pid: u32) -> Option<String> {
    fs::read_to_string(format!("/proc/{pid}/stat")).ok()
}

/// The rule-5 fallback: the engine leaders [`kill_all`] can still reach
/// without the registry - only those the supervisor recorded at spawn
/// ([`record_leader`]) and has not reaped, each still this process's live
/// child leading its own group with the recorded start time (review round 3:
/// a child that is no engine, or a number that changed hands, is never
/// touched), by pidfd. Every recorded leader is accounted for: killed when a
/// signal reached it, refused otherwise (a zombie, gone, or refused) - it never
/// silently does nothing. The gate is held for the whole pass: no reap can
/// free a number between its check and its open.
fn fallback_kill_all() -> RegistryKill {
    let leaders = REAP_KILL_GATE.lock().unwrap_or_else(PoisonError::into_inner);
    let mut killed = 0;
    let mut refused = Vec::new();
    for &(pid, start) in leaders.iter() {
        let same = tree::identity(pid).is_some_and(|(now, _)| now == start);
        if !same || !still_our_leader(pid) {
            refused.push(pid);
            continue;
        }
        // `open_target` refuses the numbers that could reach anything but
        // exactly this process (0, 1, the own pid or group) before any
        // syscall.
        match signal::open_target(pid) {
            Ok(Some(pidfd)) => match signal::to_pidfd(&pidfd, Signal::KILL) {
                Ok(()) => killed += 1,
                Err(_) => refused.push(pid),
            },
            _ => refused.push(pid),
        }
    }
    RegistryKill {
        engines: leaders.len(),
        killed,
        refused,
    }
}

/// True while `pid` is still this process's live (not zombie) child leading
/// its own process group: its `/proc/<pid>/stat` names this process as the
/// parent (field 4) and the pid as its group (field 5), state not `Z`. A read
/// that fails answers `false`.
fn still_our_leader(pid: u32) -> bool {
    let Some(stat) = read_stat(pid) else {
        return false;
    };
    let Some(close) = stat.rfind(')') else {
        return false;
    };
    let mut fields = stat[close + 1..].split_whitespace();
    let state = fields.next();
    let parent = fields.next().and_then(|word| word.parse::<u32>().ok());
    let group = fields.next().and_then(|word| word.parse::<u32>().ok());
    state.is_some_and(|state| state != "Z") && parent == Some(std::process::id()) && group == Some(pid)
}

#[cfg(test)]
mod tests {
    use super::{fallback_kill_all, gated_reap, kill_entry, record_leader, Entry, REAP_KILL_GATE};
    use crate::process::tree;
    use std::os::unix::process::CommandExt;
    use std::process::{Child, Command};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{mpsc, Arc, PoisonError};
    use std::time::{Duration, Instant};

    /// A `sleep` of the test's own, leading its own process group (as an
    /// engine leader does), so a group signal by its number would reach it.
    fn own_group_sleep() -> Child {
        match Command::new("sleep").arg("30").process_group(0).spawn() {
            Ok(child) => child,
            Err(e) => panic!("sleep spawns: {e}"),
        }
    }

    /// The process is still alive (not gone, not a zombie) after `wait`.
    fn alive_after(child: &mut Child, wait: Duration) -> bool {
        let until = Instant::now() + wait;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => return false,
                Ok(None) => {}
                Err(e) => panic!("try_wait: {e}"),
            }
            if Instant::now() >= until {
                return true;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn entry_for(pid: u32, reaped: bool) -> Entry {
        Entry {
            pid,
            pidfd: None,
            members: Vec::new(),
            reaped: Arc::new(AtomicBool::new(reaped)),
        }
    }

    /// Review M1: once the flag says the leader is reaped, `kill_entry` sends
    /// NOTHING by the leader's number or group - its number may be a
    /// stranger's by then. The stand-in is a live process of the test's own in
    /// its own group under that number, and it must survive.
    #[test]
    fn a_reaped_flag_stops_every_signal_by_the_number() {
        let mut child = own_group_sleep();
        let entry = entry_for(child.id(), true);
        let (killed, refused) = kill_entry(&entry);
        assert!(!killed, "nothing was signalled, so nothing was killed");
        assert!(refused.is_empty(), "nothing sent, nothing refused: {refused:?}");
        assert!(
            alive_after(&mut child, Duration::from_millis(300)),
            "a process under the number of a reaped leader got a signal"
        );
        let _ = child.kill();
        let _ = child.wait();
    }

    /// The other side: an unreaped leader without a pin is killed by its
    /// number and group, as the stop ladder's last rung does.
    #[test]
    fn an_unreaped_leader_is_killed_by_its_number() {
        let mut child = own_group_sleep();
        let entry = entry_for(child.id(), false);
        let (killed, _refused) = kill_entry(&entry);
        assert!(killed, "the live, unreaped leader was killed");
        assert!(
            !alive_after(&mut child, Duration::from_secs(5)),
            "the unreaped leader survived its KILL"
        );
    }

    /// `gated_reap` sets the flag when it reaped and when the wait failed,
    /// never while the leader still runs.
    #[test]
    fn gated_reap_sets_the_flag_only_on_a_reap_or_a_failure() {
        let flag = AtomicBool::new(false);
        let still: std::io::Result<Option<u8>> = gated_reap(u32::MAX, &flag, || Ok(None));
        assert!(
            matches!(still, Ok(None)) && !flag.load(Ordering::SeqCst),
            "still running: no flag"
        );
        let reaped = gated_reap(u32::MAX, &flag, || Ok(Some(0_u8)));
        assert!(
            matches!(reaped, Ok(Some(0))) && flag.load(Ordering::SeqCst),
            "reaped: flag set"
        );
        let failed_flag = AtomicBool::new(false);
        let failed: std::io::Result<Option<u8>> =
            gated_reap(u32::MAX, &failed_flag, || Err(std::io::Error::other("ECHILD")));
        assert!(
            failed.is_err() && failed_flag.load(Ordering::SeqCst),
            "failed wait: flag set"
        );
    }

    /// The interleave (review M1, the integrator's barrier test): while a kill
    /// holds the gate, a reap on another thread cannot happen - it waits, the
    /// flag stays clear, so the kill's signals by the number all go before the
    /// reap. When the gate is let go the reap completes and sets the flag.
    #[test]
    fn a_reap_waits_for_a_kill_that_holds_the_gate() {
        let flag = Arc::new(AtomicBool::new(false));
        let (started, ready) = mpsc::channel();
        let (done_tx, done) = mpsc::channel();
        let gate = REAP_KILL_GATE.lock().unwrap_or_else(PoisonError::into_inner);
        let reaper_flag = Arc::clone(&flag);
        let reaper = std::thread::spawn(move || {
            let _ = started.send(());
            let answer: std::io::Result<Option<u8>> = gated_reap(u32::MAX, &reaper_flag, || Ok(Some(0)));
            let _ = done_tx.send(answer.is_ok());
        });
        assert!(ready.recv().is_ok(), "the reaper starts");
        assert!(
            done.recv_timeout(Duration::from_millis(300)).is_err(),
            "the reap completed while a kill held the gate"
        );
        assert!(
            !flag.load(Ordering::SeqCst),
            "the flag was set while a kill held the gate"
        );
        drop(gate);
        match done.recv_timeout(Duration::from_secs(5)) {
            Ok(ok) => assert!(ok, "the reap answered an error"),
            Err(e) => panic!("the reap never completed once the gate was free: {e}"),
        }
        assert!(flag.load(Ordering::SeqCst), "the reap set the flag");
        assert!(reaper.join().is_ok(), "the reaper thread ends");
    }

    /// Review round 3 (`DeepSeek` MEDIUM 1): the member snapshot holds the
    /// leader itself (the tree read starts at its root), so the member loop
    /// must never signal the leader by number - the gated, flag-checked send
    /// is the only path that may. With no pidfd and the flag set, a process
    /// under the leader's number must survive every send of `kill_entry`.
    #[test]
    fn the_member_loop_never_signals_the_leader_number() {
        let mut child = own_group_sleep();
        let pid = child.id();
        let members = match tree::read_members(pid) {
            Ok(members) => members,
            Err(e) => panic!("the stand-in's tree reads: {e}"),
        };
        assert!(
            members.iter().any(|member| member.pid == pid),
            "the snapshot holds the root, as at spawn: {members:?}"
        );
        let mut entry = entry_for(pid, true);
        entry.members = members
            .into_iter()
            .map(|mut member| {
                member.pidfd = None;
                member
            })
            .collect();
        let _ = kill_entry(&entry);
        let alive = alive_after(&mut child, Duration::from_millis(300));
        let _ = child.kill();
        let _ = child.wait();
        assert!(alive, "the member loop signalled the leader's number after the reap");
    }

    /// Review round 3 (`DeepSeek` MEDIUM 2): the rule-5 fallback ends only the
    /// engines the supervisor spawned. A direct child of this process leading
    /// its own group that the supervisor never spawned survives it.
    #[test]
    fn the_fallback_spares_a_child_that_is_no_engine() {
        let mut stranger = own_group_sleep();
        let mut engine = own_group_sleep();
        record_leader(engine.id());
        let report = fallback_kill_all();
        let alive = alive_after(&mut stranger, Duration::from_millis(300));
        let engine_alive = alive_after(&mut engine, Duration::from_secs(5));
        let _ = stranger.kill();
        let _ = stranger.wait();
        let _ = engine.kill();
        let _ = engine.wait();
        assert!(
            !engine_alive,
            "the fallback spared a recorded engine leader: {report:?}"
        );
        assert_eq!(
            (report.engines, report.killed),
            (1, 1),
            "one recorded engine, one kill: {report:?}"
        );
        assert!(alive, "the fallback killed a child that is no engine: {report:?}");
        assert!(
            !report.refused.contains(&stranger.id()),
            "the fallback listed a child that is no engine: {report:?}"
        );
    }

    /// Review round 3: the fallback signals a recorded leader only while its
    /// start time still matches the record - a number that changed hands is
    /// refused, never signalled.
    #[test]
    fn the_fallback_refuses_a_number_whose_start_time_changed() {
        let mut child = own_group_sleep();
        let pid = child.id();
        let Some((start, _)) = tree::identity(pid) else {
            panic!("the stand-in's identity reads")
        };
        REAP_KILL_GATE
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((pid, start + 1));
        let report = fallback_kill_all();
        let alive = alive_after(&mut child, Duration::from_millis(300));
        let _ = child.kill();
        let _ = child.wait();
        assert!(alive, "a leader whose start time changed was signalled: {report:?}");
        assert!(
            report.refused.contains(&pid),
            "it is refused, never a silent skip: {report:?}"
        );
    }
}
