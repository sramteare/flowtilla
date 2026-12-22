//! The shared per-test process marker (`support/proc_marker.rs`): a process
//! that names the same port but does not carry this test's marker is never
//! this test's, and one that carries it is found.

#[path = "support/proc_marker.rs"]
mod proc_marker;

use std::net::TcpListener;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// A free loopback port, released at once (a listen address for one socat).
fn free_port() -> u16 {
    match TcpListener::bind(("127.0.0.1", 0)).and_then(|listener| listener.local_addr()) {
        Ok(addr) => addr.port(),
        Err(e) => panic!("a free loopback port binds: {e}"),
    }
}

/// A socat forwarding a fresh port to `target`; with `marked` it carries the
/// test's marker for `target`, without it the variable is removed.
fn socat_to(target: u16, marked: bool) -> Child {
    let [name, value] = proc_marker::mark_pair(target);
    let mut command = Command::new("socat");
    command
        .arg(format!("TCP-LISTEN:{},bind=127.0.0.1,reuseaddr,fork", free_port()))
        .arg(format!("TCP:127.0.0.1:{target}"))
        .env_remove(&name)
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if marked {
        command.env(&name, &value);
    }
    match command.spawn() {
        Ok(child) => child,
        Err(e) => panic!("socat spawns (install it: apt install socat): {e}"),
    }
}

/// True once `/proc/<pid>/cmdline` names socat (the spawn has exec'd).
fn is_socat(pid: u32) -> bool {
    std::fs::read(format!("/proc/{pid}/cmdline")).is_ok_and(|raw| {
        raw.split(|b| *b == 0)
            .next()
            .is_some_and(|word| word.ends_with(b"socat"))
    })
}

/// A socat another run left forwarding to the same port is not this test's;
/// the marked one is found, by `our_socats` and by `our_procs` alike.
#[test]
fn a_foreign_process_on_the_same_port_is_not_this_tests() {
    let target = free_port();
    let mut foreign = socat_to(target, false);
    let mut ours = socat_to(target, true);
    let deadline = Instant::now() + Duration::from_secs(10);
    while !(is_socat(foreign.id()) && is_socat(ours.id())) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    let socats = proc_marker::our_socats(target);
    let any = proc_marker::our_procs(target, |_| true);
    let _ = foreign.kill();
    let _ = ours.kill();
    let _ = foreign.wait();
    let _ = ours.wait();
    assert!(
        !socats.contains(&foreign.id()) && !any.contains(&foreign.id()),
        "a foreign socat {} on the port {target} was taken for this test's: {socats:?} / {any:?}",
        foreign.id()
    );
    assert_eq!(socats, vec![ours.id()], "our_socats finds exactly the marked socat");
    assert!(any.contains(&ours.id()), "our_procs finds the marked socat: {any:?}");
}
