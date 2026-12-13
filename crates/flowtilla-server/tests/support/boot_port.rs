//! The shared spawn-with-a-fresh-port helper of the boot tests (the port
//! race of 2026-12-11): a free port is taken by binding `127.0.0.1:0`,
//! reading the number and DROPPING the listener, and only later the spawned
//! child binds it - a concurrent gate can take the port in between, and the
//! child then refuses to start (`main.rs`'s bind-first refusal:
//! `port <N> is in use (--port <N>)`, exit REFUSED). A child cannot report a
//! `:0` port generically (the conformance target is any engine's command line
//! with a `{port}` slot, and no engine owes a line naming the port it bound),
//! so the retry lives on THIS side: [`spawn_on_fresh_port`] takes a candidate
//! port, spawns through the caller's own spawn closure, and watches the child
//! every [`POLL`] for at most [`REFUSAL_WAIT`], returning the MOMENT one of
//! three things is true:
//!
//! - the child EXITED: the next candidate is tried when its stderr log names
//!   a taken port (`TAKEN_PORT_TEXTS`), and it is handed back otherwise;
//! - the child is READY: its stderr log carries `flowtilla`'s ready line for
//!   THIS port, `ready http://127.0.0.1:<port>/` - the line `main.rs` writes
//!   right after its own bind succeeded - and it is handed back at once, so a
//!   healthy child costs no part of the bound;
//! - the bound passes: the child is handed back as it is.
//!
//! A bare TCP connect is never the ready signal: a foreign process that took
//! the port would answer it. A child that is still running at the bound, or
//! that exited for any other reason, is returned as it is - the test judges
//! it.
//!
//! This file is shared through `#[path = "support/boot_port.rs"]` by every
//! boot test that picks a port and hands it to a spawned child, so it must
//! carry no `unwrap`/`expect` of its own (it is included into test binaries
//! that carry none): every failure names itself with `panic!`.

use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Child;
use std::time::{Duration, Instant};

/// The ports the boot rigs never hand out (the conformance runner reserves
/// the same two).
const RESERVED_PORTS: [u16; 2] = [8000, 8013];
/// The bound of one spawn attempt's watch: the helper polls every [`POLL`]
/// for at most this long and returns the MOMENT the child exits, is ready
/// (its ready line for this port is in the stderr log), or the bound passes -
/// so a healthy child is handed back as soon as it is ready, never after the
/// whole bound, and a slow refusal cannot hide behind it.
const REFUSAL_WAIT: Duration = Duration::from_secs(3);
/// The poll interval of the watch.
const POLL: Duration = Duration::from_millis(20);
/// The most spawn attempts one call makes before it gives up, naming every
/// port it tried.
const MAX_ATTEMPTS: usize = 5;
/// The log texts that say a child exited because the port was taken, the real
/// forms only: `flowtilla`'s own bind-first refusal
/// (`port <N> is in use (--port <N>)`, matched on `is in use (--port`) and the
/// Python/socat bind refusals (`Address already in use`, `Errno 98`). A bare
/// `is in use` matches nothing here: a child that says `device is in use` did
/// not find its port taken, and the test judges it.
const TAKEN_PORT_TEXTS: [&str; 3] = ["is in use (--port", "Address already in use", "Errno 98"];
/// The host part of the ready line of a child spawned on a candidate port:
/// the candidates are loopback ports (a `127.0.0.1:0` bind, dropped) and the
/// boot rigs spawn `flowtilla` with `--host 127.0.0.1`.
const READY_HOST: &str = "127.0.0.1";

/// What one spawn attempt hands to [`spawn_on_fresh_port`]: the child and
/// the file its stderr writes to (the log both the taken-port check and the
/// ready line read).
pub struct Spawned {
    /// The spawned child.
    pub child: Child,
    /// The file the child's stderr is redirected into.
    pub err_log: PathBuf,
}

/// Spawn through `make` on candidates of `ports` until one is not refused:
/// at most [`MAX_ATTEMPTS`] attempts. Every attempt is watched by [`watch`],
/// which returns the moment the child exits, is ready (its ready line for
/// this port is in the stderr log), or [`REFUSAL_WAIT`] passes. A child that
/// exited with a taken-port line in its stderr log is gone (the watch reaps
/// it) and the next candidate is tried; a child that is ready, still running
/// at the bound, or exited for any other reason, is returned with the port it
/// was spawned on - a healthy child comes back as soon as it is ready, so the
/// call never costs the whole bound.
///
/// # Panics
///
/// When every candidate taken - at most [`MAX_ATTEMPTS`] of them - was
/// refused before the child bound it: the panic names every port tried.
#[must_use]
pub fn spawn_on_fresh_port(mut make: impl FnMut(u16) -> Spawned, ports: impl Iterator<Item = u16>) -> (Child, u16) {
    let mut tried: Vec<u16> = Vec::new();
    for port in ports.take(MAX_ATTEMPTS) {
        let Spawned { mut child, err_log } = make(port);
        match watch(&mut child, &err_log, &ready_line(port), REFUSAL_WAIT) {
            Watch::Exited if err_log_names_a_taken_port(&err_log) => tried.push(port),
            Watch::Exited | Watch::Ready | Watch::Cap => return (child, port),
        }
    }
    panic!(
        "every one of the {} candidate ports {} was taken before the child bound it",
        tried.len(),
        tried.iter().map(u16::to_string).collect::<Vec<_>>().join(", ")
    );
}

/// The default candidate source: one fresh port per [`Iterator::next`],
/// taken the way the boot tests' own `free_port` takes it - bind
/// `127.0.0.1:0`, read the port, DROP the listener - skipping the reserved
/// ports. The drop is the race [`spawn_on_fresh_port`] exists for: the
/// helper retries when the child finds its port taken.
pub struct FreshPorts;

/// The default candidate iterator of [`spawn_on_fresh_port`].
#[must_use]
pub fn fresh_ports() -> FreshPorts {
    FreshPorts
}

impl Iterator for FreshPorts {
    type Item = u16;

    fn next(&mut self) -> Option<u16> {
        for _ in 0..100 {
            let listener = match TcpListener::bind("127.0.0.1:0") {
                Ok(listener) => listener,
                Err(err) => panic!("a free loopback port binds: {err}"),
            };
            let port = match listener.local_addr() {
                Ok(addr) => addr.port(),
                Err(err) => panic!("the bound address reads: {err}"),
            };
            drop(listener);
            if !RESERVED_PORTS.contains(&port) {
                return Some(port);
            }
        }
        panic!("no free loopback port was found in 100 binds");
    }
}

/// What one watch of one spawn attempt saw, and what the helper goes on with.
enum Watch {
    /// The child EXITED inside the bound: the helper reads its stderr log and
    /// decides between the next candidate and handing it back.
    Exited,
    /// The child is READY: its stderr log carries [`ready_line`] for the port
    /// it was spawned on. A bare TCP connect never stands for this - a foreign
    /// process that took the port would answer it.
    Ready,
    /// The bound passed with the child still running and no ready line yet.
    Cap,
}

/// The ready line of a child spawned on `port`: what `flowtilla` writes to its
/// stderr the moment its own bind succeeded (`main.rs`:
/// `ready http://{host}:{port}/v1`), and so the helper's READY signal.
fn ready_line(port: u16) -> String {
    format!("ready http://{READY_HOST}:{port}/")
}

/// Poll `child` every [`POLL`] for at most `within`, returning the MOMENT one
/// of the three [`Watch`]s is true: the child exited (this REAPS it - a
/// refused child leaves no zombie), its stderr log carries `ready` (the line
/// [`ready_line`] names for the port this child was spawned on), or the bound
/// passed with it still running.
fn watch(child: &mut Child, err_log: &Path, ready: &str, within: Duration) -> Watch {
    let deadline = Instant::now() + within;
    loop {
        if let Ok(Some(_)) = child.try_wait() {
            return Watch::Exited;
        }
        if err_log_names_the_ready_line(err_log, ready) {
            return Watch::Ready;
        }
        if Instant::now() >= deadline {
            return Watch::Cap;
        }
        std::thread::sleep(POLL);
    }
}

/// The child's stderr log as text, or `None` when it cannot be read.
fn err_log_text(err_log: &Path) -> Option<String> {
    fs::read_to_string(err_log).ok()
}

/// True when the child's stderr log carries one of [`TAKEN_PORT_TEXTS`]:
/// the child exited because the port was taken, not for any other reason.
/// A log that cannot be read answers false - an unreadable log proves
/// nothing, and the test judges the child.
fn err_log_names_a_taken_port(err_log: &Path) -> bool {
    let Some(text) = err_log_text(err_log) else {
        return false;
    };
    TAKEN_PORT_TEXTS.iter().any(|needle| text.contains(needle))
}

/// True when the child's stderr log carries `ready`: the child bound its port
/// and announced it. A log that cannot be read answers false - nothing is
/// proven, and the watch goes on to the bound.
fn err_log_names_the_ready_line(err_log: &Path, ready: &str) -> bool {
    let Some(text) = err_log_text(err_log) else {
        return false;
    };
    text.contains(ready)
}
