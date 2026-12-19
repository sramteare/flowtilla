//! The child's port: never the live router's ports, chosen from the
//! kernel's ephemeral range, with the child's address-in-use answered.
//!
//! Python: no counterpart - the generic OpenAI-HTTP child is new (plan §6
//! P1: "child port choice (never 8000/8013, retry on EADDRINUSE)"). The
//! Python router owns :8000 and never moves, and its test rule is the one
//! here: "the live router on :8000 is never restarted or stopped; test
//! servers use other ports (never 8000/8013)" (plan §7.8).

use std::collections::HashSet;
use std::fs;
use std::io;
use std::net::TcpListener;
use std::path::Path;

/// The ports a child may never take: the live Python router's :8000 and
/// its :8013 (plan §7.8, §10).
pub const RESERVED_PORTS: [u16; 2] = [8000, 8013];

/// True when `port` is one a child may never take.
#[must_use]
pub fn is_reserved(port: u16) -> bool {
    RESERVED_PORTS.contains(&port)
}

/// A free port for the child: bind 127.0.0.1:0, read the port the kernel
/// chose, drop the listener, and loop while it is a [`RESERVED_PORTS`]
/// entry. The kernel's ephemeral range does not reach 8000 or 8013; the
/// loop is the guarantee, not the range. The port is free when answered -
/// between the drop and the child's bind another program may take it, which
/// is what [`is_address_in_use`] and the adapter's retry answer.
///
/// # Errors
/// The bind itself fails (no address, no permission): there is no port to
/// answer, and the caller's launch fails with it.
pub fn pick_port() -> io::Result<u16> {
    loop {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let port = listener.local_addr()?.port();
        if !is_reserved(port) {
            return Ok(port);
        }
        // The listener drops here: the port goes back to the kernel.
    }
}

/// How many fresh-port picks a BP2 relaunch gets before it gives up (L2):
/// the kernel's ephemeral picks can hand back a port this start already died
/// address-in-use on, so a tried port is re-picked, at most this many times.
const MAX_FRESH_PICKS: usize = 8;

/// A fresh port for a BP2 relaunch (L2): [`pick_port`]'s answer, minus the
/// ports in `tried` — the ports this start already died address-in-use on are
/// never handed back, so a retry never relaunches onto a port that just
/// failed. `pick` runs one kernel pick per attempt (production passes
/// [`pick_port`]; the unit test's fake stands in for it): an attempt that
/// hands back a tried port re-picks, at most [`MAX_FRESH_PICKS`] picks in
/// all.
///
/// # Errors
/// The bind itself fails, or every one of the [`MAX_FRESH_PICKS`] picks
/// handed back a port already tried: the relaunch gives up with the note.
pub fn pick_fresh_port(tried: &[u16], mut pick: impl FnMut() -> io::Result<u16>) -> io::Result<u16> {
    for _ in 0..MAX_FRESH_PICKS {
        let port = pick()?;
        if !tried.contains(&port) {
            return Ok(port);
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AddrInUse,
        format!("{MAX_FRESH_PICKS} picks in a row each handed back a port already tried"),
    ))
}

/// True when the child's error text is an address-in-use failure: the errno
/// name or the strerror text, in either case. The adapter answers it by
/// picking another port and retrying the launch (plan §6 P1: "retry on
/// EADDRINUSE when the child reports it"); the Python has no counterpart,
/// the generic child being new.
#[must_use]
pub fn is_address_in_use(error_text: &str) -> bool {
    let lower = error_text.to_ascii_lowercase();
    lower.contains("eaddrinuse") || lower.contains("address already in use")
}

/// The socket inodes of every LISTEN (`0A`) socket on `port`, read from
/// `/proc/net/tcp` and `/proc/net/tcp6`. A file or a line that cannot be
/// parsed contributes nothing: an unseen LISTEN socket can only ever make
/// [`port_is_ours`] answer "not ours", which the caller then surfaces.
///
/// Modelled on the conformance runner's `listen_inodes_on_port`
/// (`crates/flowtilla-conformance/src/runner.rs`, the LC4 DS fix for "a
/// foreign listener on the chosen port is not the target"): the engine crate
/// may not depend on the conformance crate, so the reading is copied here
/// rather than shared.
#[must_use]
pub fn listen_inodes_on_port(port: u16) -> HashSet<u64> {
    let mut inodes = HashSet::new();
    for path in ["/proc/net/tcp", "/proc/net/tcp6"] {
        let Ok(text) = fs::read_to_string(path) else {
            continue;
        };
        // Every line but the header carries one socket; the ones that parse
        // to a LISTEN on `port` contribute their inode.
        for line in text.lines().skip(1) {
            if let Some((line_port, inode)) = listen_socket_line(line) {
                if line_port == port {
                    inodes.insert(inode);
                }
            }
        }
    }
    inodes
}

/// One `/proc/net/tcp*` line as the `(port, inode)` of a LISTEN (`0A`)
/// socket, `None` for any line that is not one. The line's shape is
/// `sl local_address rem_address st tx_queue:rx_queue tr:tm->when
/// retrnsmt uid timeout inode ...` (`man 5 proc`): the state sits at field
/// 3, the local address (hex `ADDR:PORT`) at field 1, the inode at field
/// 9. The same reading the conformance runner's `listen_inodes_on_port`
/// does inline (`crates/flowtilla-conformance/src/runner.rs`).
fn listen_socket_line(line: &str) -> Option<(u16, u64)> {
    let fields: Vec<&str> = line.split_whitespace().collect();
    if fields.len() < 10 || fields[3] != "0A" {
        return None;
    }
    let hex_port = fields[1].rsplit(':').next()?;
    let port = u16::from_str_radix(hex_port, 16).ok()?;
    let inode = fields[9].parse::<u64>().ok()?;
    // An inode of 0 is no socket at all.
    (inode != 0).then_some((port, inode))
}

/// The inodes of every `socket:[<inode>]` target among the fds of the
/// process tree `pids`: the union of the tree's socket descriptors. A pid
/// whose `/proc/<pid>/fd` cannot be read (it exited, or it is not ours to
/// read) contributes nothing: its sockets are treated as NOT held, so a
/// tree whose fds are invisible can only lose the ownership check, never
/// win it unproven.
///
/// Modelled on the conformance runner's `tree_socket_inodes`
/// (`crates/flowtilla-conformance/src/runner.rs`): the runner reads the
/// tree of a child it owns and walks it there; the adapter is handed the
/// tree this start reported (refreshed by the caller), so the pids come as
/// given and only the fd reading is copied.
#[must_use]
pub fn tree_socket_inodes(pids: &[u32]) -> HashSet<u64> {
    let mut inodes = HashSet::new();
    for pid in pids {
        let Ok(fds) = fs::read_dir(format!("/proc/{pid}/fd")) else {
            continue;
        };
        for fd in fds.flatten() {
            if let Some(inode) = fd_socket_inode(&fd.path()) {
                inodes.insert(inode);
            }
        }
    }
    inodes
}

/// One fd's `socket:[<inode>]` target as its inode, `None` for any other
/// target (a regular file, a pipe, a link that cannot be read). The same
/// reading the conformance runner's `tree_socket_inodes` does inline
/// (`crates/flowtilla-conformance/src/runner.rs`).
fn fd_socket_inode(path: &Path) -> Option<u64> {
    let link = fs::read_link(path).ok()?;
    let target = link.to_string_lossy();
    let rest = target.strip_prefix("socket:[")?;
    let digits = rest.strip_suffix(']')?;
    digits.parse::<u64>().ok()
}

/// True when every LISTEN socket on `port` is held by the process tree
/// `pids`, and there is at least one: `!listen.is_empty() && tree ⊇ listen`.
///
/// Modelled on the conformance runner's `port_is_ours`
/// (`crates/flowtilla-conformance/src/runner.rs`, the LC4 DS fix):
/// [`pick_port`] binds `:0`, reads the port and DROPS the listener, so
/// between that drop and the child's bind another local process can take
/// the port and answer the health probe. The `/proc` evidence closes the
/// window: the LISTEN inodes of the port ([`listen_inodes_on_port`]) must
/// all sit in the `socket:[...]` fds of the tree ([`tree_socket_inodes`])
/// — nothing listening means not ours (an inode our tree holds cannot be
/// proven), and any LISTEN inode outside the tree means a foreign listener
/// shares the port.
#[must_use]
pub fn port_is_ours(port: u16, pids: &[u32]) -> bool {
    let listen = listen_inodes_on_port(port);
    !listen.is_empty() && tree_socket_inodes(pids).is_superset(&listen)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// L2's re-pick: a picker that hands back a TRIED port re-picks, the
    /// first untried answer is the fresh port, and a picker that only hands
    /// back tried ports gives up after [`MAX_FRESH_PICKS`] picks — never a
    /// 9th. (The P3 plant — a pick that ignores `tried` — answers the tried
    /// port at once, and the give-up case fails.)
    #[test]
    fn pick_fresh_port_never_hands_back_a_tried_port() {
        let mut picks = 0;
        let fresh = match pick_fresh_port(&[7000, 7001], || {
            picks += 1;
            Ok(if picks == 1 { 7000 } else { 7002 })
        }) {
            Ok(port) => port,
            Err(e) => panic!("the second pick is fresh: {e}"),
        };
        assert_eq!(fresh, 7002, "the first untried pick is the fresh port");
        assert_eq!(picks, 2, "the tried first pick was re-picked, not given up on");

        let mut picks = 0;
        match pick_fresh_port(&[7000], || {
            picks += 1;
            Ok(7000)
        }) {
            Ok(port) => panic!("a tried port was handed back as fresh: {port}"),
            Err(e) => assert_eq!(e.kind(), io::ErrorKind::AddrInUse),
        }
        assert_eq!(picks, MAX_FRESH_PICKS, "the picks are bounded, never endless");
    }

    /// A bind failure answers as itself — the relaunch's give-up path carries
    /// its note.
    #[test]
    fn pick_fresh_port_answers_a_failed_bind() {
        match pick_fresh_port(&[], || Err(io::Error::other("no address"))) {
            Ok(port) => panic!("a failed bind answers a port: {port}"),
            Err(e) => assert_eq!(e.kind(), io::ErrorKind::Other),
        }
    }
}
