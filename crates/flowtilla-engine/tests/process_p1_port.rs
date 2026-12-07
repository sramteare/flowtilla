//! The child port choice of the process supervisor (plan §6 P1: "child
//! port choice (never 8000/8013, retry on EADDRINUSE)"). The filter is a
//! pure function; `pick_port` binds 127.0.0.1:0 and reads the kernel's
//! answer, never touching 8000 or 8013.
//!
//! Python: no counterpart - the generic OpenAI-HTTP child is new (plan §6
//! P1); the rule is the repo's own: the live router on :8000 is never
//! restarted or stopped, test servers use other ports (plan §7.8).

// A test may expect: the kernel answers a free port, and a bind that fails
// is a bug in the environment, not a case to answer for.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::process::port::{is_address_in_use, is_reserved, pick_port, RESERVED_PORTS};

/// The reserved ports are the live router's: :8000 and :8013 (plan §7.8).
#[test]
fn the_reserved_ports_are_the_live_router_s() {
    assert_eq!(RESERVED_PORTS, [8000, 8013]);
    assert!(is_reserved(8000), "the live router's port");
    assert!(is_reserved(8013), "the live router's second port");
    assert!(!is_reserved(8080), "an ordinary port is free");
    assert!(!is_reserved(0));
    assert!(!is_reserved(65535));
    assert!(!is_reserved(8001), "neighbouring ports are not reserved");
    assert!(!is_reserved(8012));
    assert!(!is_reserved(8014));
}

/// `pick_port` never answers a reserved port (plan §6 P1's test list: "a
/// port is never 8000/8013"). The binds are 127.0.0.1:0 - the kernel's
/// ephemeral range - so the test never touches 8000 or 8013.
#[test]
fn pick_port_never_answers_a_reserved_port() {
    for _ in 0..20 {
        let port = pick_port().expect("the kernel answers a free port");
        assert!(
            !is_reserved(port),
            "the chosen port {port} is one a child may never take"
        );
    }
}

/// The adapter's EADDRINUSE answer (plan §6 P1: "retry on EADDRINUSE when
/// the child reports it"): the errno name or the strerror text, in either
/// case; anything else is not an address-in-use.
#[test]
fn the_address_in_use_filter_reads_the_child_s_error() {
    assert!(is_address_in_use("OSError: [Errno 98] Address already in use"));
    assert!(is_address_in_use("EADDRINUSE: failed to bind"));
    assert!(is_address_in_use("address already in use"));
    assert!(is_address_in_use("ADDRESS ALREADY IN USE"));
    assert!(is_address_in_use("bind: EaddrInUse"));
    assert!(!is_address_in_use("connection refused"));
    assert!(!is_address_in_use("the engine exited (code 1)"));
    assert!(!is_address_in_use(""));
}
