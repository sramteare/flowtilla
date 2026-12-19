//! The port-race tests of the shared spawn helper (`support/boot_port.rs`,
//! the 2026-12-11 race): the helper's first candidate is a port the test
//! HOLDS bound - the concurrent gate of the race, in the flesh - a child that
//! exits for any other reason must come back un-retried, a healthy child must
//! come back as soon as it is ready (T5), and a child saying some OTHER
//! `... is in use` text must come back un-retried too (T6).
//!
//! The rig is the boot rig's: the same in-process fake (the engine crate's
//! `tests/fake_openai/fake.rs`, shared through `#[path]`), the same
//! one-profile `--config` whose child is a `socat` forwarder, the built
//! binary spawned with its streams in files. No `/tmp`: everything lives
//! under `logs/tmp/boot-port-race/<test>`. Every wait is a bounded poll on
//! a real condition. This file carries no lint allow of its own, so no
//! `unwrap`/`expect` appears in it: every fallible step names its failure.
//! `socat` is required: a missing one fails the test by name, never skips.

use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[path = "support/boot_port.rs"]
mod boot_port;
#[path = "../../flowtilla-engine/tests/fake_openai/fake.rs"]
mod fake;

use fake::{load, start, Resp, Route, Step};
use serde_json::json;

/// `result`'s value or a panic naming `what`: this file carries no lint
/// allow, so every fallible step says its failure itself.
fn or_panic<T, E: std::fmt::Display>(what: &str, result: std::result::Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(err) => panic!("{what}: {err}"),
    }
}

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is
/// git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/boot-port-race")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    or_panic("the scratch dir creates under logs/tmp", fs::create_dir_all(&dir));
    dir
}

/// `socat` is required: a PATH search names it, a missing one is a failure.
fn require_socat() {
    let found = std::env::var_os("PATH")
        .into_iter()
        .flat_map(|path| std::env::split_paths(&path).collect::<Vec<_>>())
        .map(|dir| dir.join("socat"))
        .any(|candidate| {
            fs::metadata(&candidate).is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
        });
    assert!(
        found,
        "socat is required for the port-race tests: install it (apt install socat)"
    );
    // The shared fake is copied whole into this test binary and this file
    // scripts only the parts its tests reach; the parts it does not reach
    // are referenced here so no part of the fake reads dead in this binary
    // - the reason `boot_lc5_stop.rs`'s `require_socat` keeps its own list.
    let _ = fake::fixture;
    let _ = fake::sse_steps;
    let _ = Route::post;
    let _ = Step::SseHead;
    let _ = Step::Chunk;
    let _ = Step::Stall;
    let _ = Step::Close;
}

/// The fake's fixture files live in the engine crate; `fake::fixture` would
/// resolve them under this crate's `tests/data`, which holds none of them.
fn engine_fixture(rel: &str) -> Resp {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/flowtilla-engine/tests/data/openai_child/llama_server")
        .join(rel);
    load(&path)
}

/// The fake's `/health`: first 503 (loading), then 200 (ready) - the same
/// pair the boot rig scripts for the child's readiness probe.
fn health_route() -> Route {
    let loading = vec![Step::Send(engine_fixture("health_loading.resp"))];
    let ready = vec![Step::Send(engine_fixture("health_ok.resp"))];
    Route::get("/health", vec![loading, ready])
}

/// The one-profile, one-model `--config`: the profile's child is a loopback
/// `socat` forwarder from the handed `{port}` to the fake.
fn write_config(dir: &Path, fake_port: u16) -> PathBuf {
    let config = json!({
        "version": 2,
        "server": {},
        "engine": {},
        "profiles": [{
            "name": "fakechild",
            "argv": ["socat",
                     "TCP-LISTEN:{port},bind=127.0.0.1,reuseaddr,fork",
                     format!("TCP:127.0.0.1:{fake_port}")],
            "env": [],
            "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
            "stop": "signals",
            "caps": {"tools": false, "grammar": false, "logprobs": false,
                     "vision": false, "prompt_cache": false, "multi_card": "one"},
        }],
        "models": [{"model": "m.gguf", "alias": "m",
                    "backend": "openai_child", "profile": "fakechild"}],
    });
    let path = dir.join("config.json");
    let text = or_panic("the config is valid JSON", serde_json::to_string_pretty(&config));
    or_panic("the config file writes", fs::write(&path, text));
    path
}

/// A free loopback port, HELD: the LISTEN socket lives as long as the value
/// holding it (never 8000, never 8013) - the foreign owner of the race.
fn held_free_listener() -> TcpListener {
    for _ in 0..100 {
        let listener = match TcpListener::bind("127.0.0.1:0") {
            Ok(listener) => listener,
            Err(err) => panic!("a free loopback port binds: {err}"),
        };
        let port = match listener.local_addr() {
            Ok(addr) => addr.port(),
            Err(err) => panic!("the bound address reads: {err}"),
        };
        if port != 8000 && port != 8013 {
            return listener;
        }
    }
    panic!("no free loopback port was found in 100 binds");
}

/// The pids whose parent is `pid`, read from `/proc`.
fn children_of(pid: u32) -> Vec<u32> {
    let mut kids = Vec::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return kids;
    };
    for entry in entries.flatten() {
        let Ok(candidate) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        if ppid_of(candidate) == Some(pid) {
            kids.push(candidate);
        }
    }
    kids
}

/// The parent pid of `pid` from its `/proc` stat line.
fn ppid_of(pid: u32) -> Option<u32> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let after_comm = &stat[stat.rfind(')')? + 1..];
    let mut fields = after_comm.split_whitespace();
    let _state = fields.next()?;
    fields.next()?.parse().ok()
}

/// True when `/proc/<pid>/cmdline` names `socat`.
fn is_socat(pid: u32) -> bool {
    fs::read(format!("/proc/{pid}/cmdline")).is_ok_and(|raw| {
        raw.split(|b| *b == 0)
            .next()
            .is_some_and(|word| word.ends_with(b"socat"))
    })
}

/// Every live `socat` forwarding to `fake_port`: its argv carries the fake's
/// port, which only this test run knows - so a match is always this test's
/// own (grand)child or one it failed to end.
fn socats_forwarding(fake_port: u16) -> Vec<u32> {
    let needle = format!("TCP:127.0.0.1:{fake_port}");
    let mut found = Vec::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return found;
    };
    for entry in entries.flatten() {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        if let Ok(raw) = fs::read(format!("/proc/{pid}/cmdline")) {
            let text = String::from_utf8_lossy(&raw);
            if text.contains(&needle) && text.contains("socat") {
                found.push(pid);
            }
        }
    }
    found
}

/// The end of one test: the `flowtilla` child this test spawned, the
/// `socat` forwarders it spawned, and every `socat` still forwarding to this
/// test's fake port - all of them processes the child this test spawned
/// created; nobody else's process is ever signalled (the boot tests' own
/// discipline, `boot_lc5_stop.rs`'s `Boot` drop).
fn end_of_test(child: &mut std::process::Child, fake_port: u16) {
    let pid = child.id();
    for kid in children_of(pid) {
        if is_socat(kid) {
            let _ = Command::new("kill").args(["-9", &kid.to_string()]).status();
        }
    }
    for stray in socats_forwarding(fake_port) {
        let _ = Command::new("kill").args(["-9", &stray.to_string()]).status();
    }
    let running = child.try_wait().is_ok_and(|status| status.is_none());
    if running {
        let _ = Command::new("kill").args(["-9", &pid.to_string()]).status();
    }
    let _ = child.wait();
}

/// The status code of one `GET /health` answer on `port`, or `None` when no
/// answer came (the server may not be up yet, or answered nothing).
fn health_status(port: u16) -> Option<u16> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut socket = TcpStream::connect(addr).ok()?;
    socket.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    socket.set_write_timeout(Some(Duration::from_secs(5))).ok()?;
    let req = b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: boot-port-race\r\n\
                Connection: close\r\n\r\n";
    socket.write_all(req).ok()?;
    let mut head: Vec<u8> = Vec::new();
    let mut byte = [0_u8; 1];
    while head.len() < 256 {
        let Ok(n) = socket.read(&mut byte) else { break };
        if n == 0 {
            break;
        }
        head.push(byte[0]);
        if byte[0] == b'\n' {
            break;
        }
    }
    let first_line = String::from_utf8_lossy(&head);
    let mut words = first_line.split(' ');
    let version = words.next()?;
    if !version.starts_with("HTTP/") {
        return None;
    }
    words.next()?.parse().ok()
}

/// Poll `GET /health` on `port` until it answers 200 (bounded).
fn wait_health_200(port: u16) {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if health_status(port) == Some(200) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "GET /health never answered 200 on port {port}"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Poll the fake until it has seen at least one request, and hand back every
/// request it saw (bounded). The wait is a poll because the rig's health
/// probes reach the fake through the eager first load, which starts AFTER the
/// child's ready line - and the helper hands a ready child back at once, so
/// the probes are not in the fake's log yet when the call returns.
fn wait_fake_saw_a_request(fake: &fake::Fake) -> Vec<fake::Seen> {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let seen = fake.requests();
        if !seen.is_empty() {
            return seen;
        }
        assert!(
            Instant::now() < deadline,
            "the fake never saw a request: the rig never reached it"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// (T1) The first candidate port is held bound by the test: the child
/// spawned on it is refused (`port <N> is in use`) and exits, so the helper
/// must retry on the next candidate - and the child it hands back serves
/// `/health` 200 on the SECOND port, alive.
#[test]
fn the_taken_first_port_is_retried_and_the_child_serves_on_the_second() {
    require_socat();
    let dir = scratch("the_taken_first_port_is_retried_and_the_child_serves_on_the_second");
    let fake = start(vec![health_route()]);
    // The race, in the flesh: the test holds the first candidate bound for
    // the whole run - the concurrent gate that takes a dropped port.
    let held = held_free_listener();
    let held_port = or_panic("the held port reads", held.local_addr()).port();
    let config = write_config(&dir, fake.port);
    let cache = dir.join("cache");
    or_panic("the cache dir creates", fs::create_dir_all(&cache));
    let out_log = dir.join("flowtilla.out.log");
    let err_log = dir.join("flowtilla.err.log");
    let candidates = std::iter::once(held_port).chain(boot_port::fresh_ports());
    let (mut child, port) = boot_port::spawn_on_fresh_port(
        |port| {
            let out = or_panic("the stdout log opens", fs::File::create(&out_log));
            let err = or_panic("the stderr log opens", fs::File::create(&err_log));
            let child = or_panic(
                "the flowtilla binary spawns",
                Command::new(env!("CARGO_BIN_EXE_flowtilla"))
                    .arg("--config")
                    .arg(&config)
                    .arg("--host")
                    .arg("127.0.0.1")
                    .arg("--port")
                    .arg(port.to_string())
                    .current_dir(&dir)
                    .env("XDG_CACHE_HOME", &cache)
                    .env("RUST_LOG", "info")
                    .stdout(Stdio::from(out))
                    .stderr(Stdio::from(err))
                    .spawn(),
            );
            boot_port::Spawned {
                child,
                err_log: err_log.clone(),
            }
        },
        candidates,
    );
    assert_ne!(
        port, held_port,
        "the child must not have been handed the port the test holds: it was \
         refused there and the helper had to retry on the next candidate"
    );
    wait_health_200(port);
    match child.try_wait() {
        Ok(None) => {}
        other => panic!("the child serving /health on {port} must still be running: {other:?}"),
    }
    // The fake saw the rig's health probes; every field of what it saw is
    // read here, the way `tool_gate.rs` reads them (no part of the shared
    // fake may read dead in this binary). The probes are waited for: they
    // reach the fake through the eager first load, which starts after the
    // child's ready line.
    let seen = wait_fake_saw_a_request(&fake);
    for request in &seen {
        let _ = (
            &request.method,
            &request.path,
            &request.query,
            &request.headers,
            &request.body,
        );
    }
    drop(held);
    end_of_test(&mut child, fake.port);
}

/// (T2) A child that exits for ANOTHER reason (a `--config` that is not
/// JSON: the parse refusal, exit REFUSED) is handed back as it is, never
/// retried: exactly one spawn.
#[test]
fn a_child_that_exits_for_another_reason_is_returned_not_retried() {
    let dir = scratch("a_child_that_exits_for_another_reason_is_returned_not_retried");
    // A config that is not JSON: the child exits with a parse refusal, far
    // from any taken port.
    let config = dir.join("config.json");
    or_panic("the bad config writes", fs::write(&config, "this is not a config"));
    // One line per spawn: the test counts them.
    let spawns = dir.join("spawns.log");
    let _ = fs::remove_file(&spawns);
    let cache = dir.join("cache");
    or_panic("the cache dir creates", fs::create_dir_all(&cache));
    let out_log = dir.join("flowtilla.out.log");
    let err_log = dir.join("flowtilla.err.log");
    let (mut child, _port) = boot_port::spawn_on_fresh_port(
        |port| {
            let mut log = or_panic(
                "the spawn log opens",
                std::fs::OpenOptions::new().create(true).append(true).open(&spawns),
            );
            or_panic("the spawn line writes", writeln!(log, "spawn {port}"));
            let out = or_panic("the stdout log opens", fs::File::create(&out_log));
            let err = or_panic("the stderr log opens", fs::File::create(&err_log));
            let child = or_panic(
                "the flowtilla binary spawns",
                Command::new(env!("CARGO_BIN_EXE_flowtilla"))
                    .arg("--config")
                    .arg(&config)
                    .arg("--host")
                    .arg("127.0.0.1")
                    .arg("--port")
                    .arg(port.to_string())
                    .current_dir(&dir)
                    .env("XDG_CACHE_HOME", &cache)
                    .env("RUST_LOG", "info")
                    .stdout(Stdio::from(out))
                    .stderr(Stdio::from(err))
                    .spawn(),
            );
            boot_port::Spawned {
                child,
                err_log: err_log.clone(),
            }
        },
        boot_port::fresh_ports(),
    );
    let lines = or_panic("the spawn log reads", fs::read_to_string(&spawns));
    assert_eq!(
        lines.lines().count(),
        1,
        "the bad-config child exited for another reason: exactly one spawn, \
         never a retry: {lines}"
    );
    match child.try_wait() {
        Ok(Some(_)) => {}
        other => panic!("the helper must hand the exited child back, not retry it: {other:?}"),
    }
    // The child exited on its own and the helper's exit watch reaped it:
    // nothing of this test is left to end.
    let _ = child.wait();
}

/// The boot rig's `flowtilla` spawn on `port`: the binary with the one-profile
/// `--config`, its streams in `out_log`/`err_log`, `RUST_LOG=info` so the
/// ready line reaches the stderr log - the way T1 spawns a healthy child.
fn flowtilla_on(
    dir: &Path,
    config: &Path,
    cache: &Path,
    out_log: &Path,
    err_log: &Path,
    port: u16,
) -> boot_port::Spawned {
    let out = or_panic("the stdout log opens", fs::File::create(out_log));
    let err = or_panic("the stderr log opens", fs::File::create(err_log));
    let child = or_panic(
        "the flowtilla binary spawns",
        Command::new(env!("CARGO_BIN_EXE_flowtilla"))
            .arg("--config")
            .arg(config)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .current_dir(dir)
            .env("XDG_CACHE_HOME", cache)
            .env("RUST_LOG", "info")
            .stdout(Stdio::from(out))
            .stderr(Stdio::from(err))
            .spawn(),
    );
    boot_port::Spawned {
        child,
        err_log: err_log.to_path_buf(),
    }
}

/// (T5) A HEALTHY child costs no part of the bound: the helper hands it back
/// the moment its ready line for this port lands in the stderr log - in well
/// under the helper's `REFUSAL_WAIT` bound - and the child it hands back serves
/// `/health` 200 on the returned port, alive. (The bound is 3 s; a watch that
/// waited it out on every spawn would take three times as long as this
/// assertion allows.)
#[test]
fn a_healthy_child_is_handed_back_well_under_the_bound() {
    require_socat();
    let dir = scratch("a_healthy_child_is_handed_back_well_under_the_bound");
    let fake = start(vec![health_route()]);
    let config = write_config(&dir, fake.port);
    let cache = dir.join("cache");
    or_panic("the cache dir creates", fs::create_dir_all(&cache));
    let out_log = dir.join("flowtilla.out.log");
    let err_log = dir.join("flowtilla.err.log");
    let started = Instant::now();
    let (mut child, port) = boot_port::spawn_on_fresh_port(
        |port| flowtilla_on(&dir, &config, &cache, &out_log, &err_log, port),
        boot_port::fresh_ports(),
    );
    let handed_back = started.elapsed();
    assert!(
        handed_back < Duration::from_secs(2),
        "a healthy child must be handed back as soon as its ready line is in \
         the stderr log, never after the whole bound: the call took {} ms",
        handed_back.as_millis()
    );
    wait_health_200(port);
    match child.try_wait() {
        Ok(None) => {}
        other => panic!("the child serving /health on {port} must still be running: {other:?}"),
    }
    let err_text = or_panic("the stderr log reads", fs::read_to_string(&err_log));
    assert!(
        err_text.contains(&format!("ready http://127.0.0.1:{port}/")),
        "the child's stderr log must carry its ready line for port {port}: {err_text}"
    );
    end_of_test(&mut child, fake.port);
}

/// (T6) A child whose stderr says some OTHER `... is in use` text - an `sh -c`
/// child writing `device is in use` and exiting 1 - is handed back as it is,
/// never retried: exactly one spawn. The taken-port texts are the real forms
/// only, so a bare `is in use` matches nothing here.
#[test]
fn a_child_saying_another_is_in_use_text_is_returned_not_retried() {
    let dir = scratch("a_child_saying_another_is_in_use_text_is_returned_not_retried");
    // One line per spawn: the test counts them.
    let spawns = dir.join("spawns.log");
    let _ = fs::remove_file(&spawns);
    let err_log = dir.join("child.err.log");
    let (mut child, _port) = boot_port::spawn_on_fresh_port(
        |port| {
            let mut log = or_panic(
                "the spawn log opens",
                std::fs::OpenOptions::new().create(true).append(true).open(&spawns),
            );
            or_panic("the spawn line writes", writeln!(log, "spawn {port}"));
            let err = or_panic("the stderr log opens", fs::File::create(&err_log));
            let child = or_panic(
                "the sh child spawns",
                Command::new("sh")
                    .arg("-c")
                    .arg("echo 'device is in use' >&2; exit 1")
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::from(err))
                    .spawn(),
            );
            boot_port::Spawned {
                child,
                err_log: err_log.clone(),
            }
        },
        boot_port::fresh_ports(),
    );
    let lines = or_panic("the spawn log reads", fs::read_to_string(&spawns));
    assert_eq!(
        lines.lines().count(),
        1,
        "a child saying `device is in use` did not find its port taken: \
         exactly one spawn, never a retry: {lines}"
    );
    let text = or_panic("the child's stderr log reads", fs::read_to_string(&err_log));
    assert!(
        text.contains("device is in use"),
        "the child must have said the other `is in use` text: {text}"
    );
    match child.try_wait() {
        Ok(Some(_)) => {}
        other => panic!("the helper must hand the exited child back, not retry it: {other:?}"),
    }
    // The child exited on its own and the helper's watch reaped it: nothing of
    // this test is left to end.
    let _ = child.wait();
}
