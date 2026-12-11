//! The shared spawn-with-a-fresh-port helper of the boot tests (the port
//! race of 2026-12-11): a free port is taken by binding `127.0.0.1:0`,
//! reading the number and DROPPING the listener, and only later the spawned
//! child binds it - a concurrent gate can take the port in between, and the
//! child then refuses to start (`main.rs`'s bind-first refusal:
//! `port <N> is in use`, exit REFUSED). A child cannot report a `:0` port
//! generically (the conformance target is any engine's command line with a
//! `{port}` slot, and `flowtilla`'s `--port` has no port-report line), so
//! the retry lives on THIS side: [`spawn_on_fresh_port`] takes a candidate
//! port, spawns through the caller's own spawn closure, and when the child
//! EXITS within [`REFUSAL_WAIT`] with a taken-port line in its stderr log,
//! it spawns again on the next candidate. A child that is still running at
//! the bound, or that exited for any other reason, is returned as it is -
//! the test judges it.
//!
//! This file is shared through `#[path = "support/boot_port.rs"]` by every
//! boot test that picks a port and hands it to a spawned child, so it must
//! carry no `unwrap`/`expect` of its own (it is included into test binaries
//! that carry none): every failure names itself with `panic!`.

use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, ExitStatus};
use std::time::{Duration, Instant};

/// The ports the boot rigs never hand out (the conformance runner reserves
/// the same two).
const RESERVED_PORTS: [u16; 2] = [8000, 8013];
/// How long one spawn attempt gets to exit before the helper stops watching
/// it: a bind-first refusal is over in well under this, a server that boots
/// never exits inside it, and the bound keeps a slow refusal from hiding.
const REFUSAL_WAIT: Duration = Duration::from_secs(3);
/// The poll interval of the exit watch.
const POLL: Duration = Duration::from_millis(20);
/// The most spawn attempts one call makes before it gives up, naming every
/// port it tried.
const MAX_ATTEMPTS: usize = 5;
/// The log texts that say a child exited because the port was taken:
/// `flowtilla`'s own bind-first refusal (`port <N> is in use`) and the
/// `Address already in use` of the Python/socat bind refusals.
const TAKEN_PORT_TEXTS: [&str; 2] = ["is in use", "Address already in use"];

/// What one spawn attempt hands to [`spawn_on_fresh_port`]: the child and
/// the file its stderr writes to (the log the taken-port check reads).
pub struct Spawned {
    /// The spawned child.
    pub child: Child,
    /// The file the child's stderr is redirected into.
    pub err_log: PathBuf,
}

/// Spawn through `make` on candidates of `ports` until one is not refused:
/// at most [`MAX_ATTEMPTS`] attempts. A child that exits within
/// [`REFUSAL_WAIT`] with a taken-port line in its stderr log is gone (the
/// exit watch reaps it) and the next candidate is tried; a child still
/// running at the bound, or exited for any other reason, is returned with
/// the port it was spawned on.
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
        let exited = exited_within(&mut child, REFUSAL_WAIT);
        if exited.is_some() && err_log_names_a_taken_port(&err_log) {
            tried.push(port);
            continue;
        }
        return (child, port);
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

/// Poll `child`'s exit until `within` passes: `Some(status)` the moment it
/// exited (the exit watch REAPS it - a refused child leaves no zombie),
/// `None` when it is still running at the bound.
fn exited_within(child: &mut Child, within: Duration) -> Option<ExitStatus> {
    let deadline = Instant::now() + within;
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            return Some(status);
        }
        if Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(POLL);
    }
}

/// True when the child's stderr log carries one of [`TAKEN_PORT_TEXTS`]:
/// the child exited because the port was taken, not for any other reason.
/// A log that cannot be read answers false - an unreadable log proves
/// nothing, and the test judges the child.
fn err_log_names_a_taken_port(err_log: &Path) -> bool {
    let Ok(text) = fs::read_to_string(err_log) else {
        return false;
    };
    TAKEN_PORT_TEXTS.iter().any(|needle| text.contains(needle))
}
