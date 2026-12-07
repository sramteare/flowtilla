//! The child's port: never the live router's ports, chosen from the
//! kernel's ephemeral range, with the child's address-in-use answered.
//!
//! Python: no counterpart - the generic OpenAI-HTTP child is new (plan §6
//! P1: "child port choice (never 8000/8013, retry on EADDRINUSE)"). The
//! Python router owns :8000 and never moves, and its test rule is the one
//! here: "the live router on :8000 is never restarted or stopped; test
//! servers use other ports (never 8000/8013)" (plan §7.8).

use std::io;
use std::net::TcpListener;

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
