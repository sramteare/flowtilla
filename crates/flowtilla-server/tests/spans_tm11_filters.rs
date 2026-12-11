//! TM11 round 2, item 6 - the integrator-approved hook for this task: the
//! console filter and the span filter are two filters, not one.
//!
//! Start-up used to put its `EnvFilter` on the registry, which filters EVERY
//! layer: with `RUST_LOG=warn` the `info` spans of the TM11 definitions were
//! dropped before the OpenTelemetry layer ever saw them, so a quiet console
//! also meant a silent collector. The fix moves the `EnvFilter` onto the `fmt`
//! layer and gives the OpenTelemetry layer a filter of its own that keeps
//! `flowtilla_server::telemetry::spans` at `INFO`.
//!
//! Both halves are measured here against the REAL start-up function, through a
//! child process: `init_telemetry` installs the global subscriber and writes
//! its `fmt` layer to this process's stderr, so the only way to read the
//! console is to run it in a child and read the child's pipe. The child's
//! spans go to an OTLP endpoint this test owns - a `TcpListener` on port 0 -
//! so "the span is still exported" is read off the wire and not off a mock.
//!
//! The probe (`tm11_console_probe`) is the child: it calls `init_telemetry`,
//! writes one line at each of the three levels, opens one TM11 span and exits.
//! In the parent's own run it has nothing to probe and does nothing; the
//! assertions live in the three tests below, which spawn it.

#![cfg(feature = "otel")]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::process::Command;
use std::sync::mpsc::{sync_channel, Receiver};
use std::thread;
use std::time::Duration;

use flowtilla_server::startup::init_telemetry;
use flowtilla_server::telemetry::spans::{self, Api};

/// The probe's three console lines, one per level. The marker is in the message
/// so a line can be looked for without parsing the console's own format.
const DEBUG_LINE: &str = "tm11-probe-debug";
const INFO_LINE: &str = "tm11-probe-info";
const WARN_LINE: &str = "tm11-probe-warn";

/// The name of the span the probe opens: what the collector receives, looked
/// for as the raw bytes of the OTLP request body (the span name travels
/// through the protocol as a plain string).
const SPAN_NAME: &[u8] = b"http.server";

/// How long the parent waits for the probe's batch to reach its listener. The
/// probe flushes and shuts its provider down before it exits, so by the time
/// the child is gone the batch has either arrived or the test fails.
const BATCH_TIMEOUT: Duration = Duration::from_secs(30);

/// A value a test cannot run without: the crate denies `expect()` and
/// `unwrap()` (the workspace lints), so a harness says why it stopped through
/// `panic!` rather than through either.
fn must<T, E: std::fmt::Debug>(result: Result<T, E>, what: &str) -> T {
    match result {
        Ok(value) => value,
        Err(err) => panic!("{what}: {err:?}"),
    }
}

/// The probe: `RUST_LOG` from `TM11_PROBE_RUST_LOG` (absent means the variable
/// is unset, which is start-up's own `info` default) and the OTLP endpoint from
/// `TM11_PROBE_ENDPOINT`. One line per level, one span, then exit - the exit
/// drops the `Telemetry`, whose `shutdown` flushes the batch to the listener.
///
/// A harness, not an assertion: with `TM11_PROBE` unset - the parent's own run
/// of this binary - there is nothing to probe and it does nothing.
#[test]
fn tm11_console_probe() {
    if std::env::var("TM11_PROBE").is_err() {
        return;
    }
    let rust_log = std::env::var("TM11_PROBE_RUST_LOG").ok();
    let endpoint = std::env::var("TM11_PROBE_ENDPOINT").ok();
    let telemetry = must(
        init_telemetry(|key: &str| match key {
            "RUST_LOG" => rust_log.clone(),
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT" => endpoint.clone(),
            _ => None,
        }),
        "the probe installs the subscriber once",
    );

    tracing::debug!(DEBUG_LINE);
    tracing::info!(INFO_LINE);
    tracing::warn!(WARN_LINE);

    let span = spans::http_server("POST", "/v1/probe", "/v1/probe", Some("m"), Api::Control, None);
    let entered = span.enter();
    spans::record_http_status(&span, 200);
    drop(entered);
    drop(span);
    drop(telemetry);
}

/// One OTLP request off the wire: its headers and its body. The exporter is
/// reqwest's blocking client over http/proto, which frames the batch with a
/// `Content-Length`.
fn read_one_request(stream: &mut TcpStream) -> std::io::Result<(String, Vec<u8>)> {
    let mut head = Vec::new();
    let mut chunk = [0u8; 4096];
    while !head.windows(4).any(|window| window == b"\r\n\r\n") {
        let read = stream.read(&mut chunk)?;
        if read == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "the exporter closed the connection before its headers ended",
            ));
        }
        head.extend_from_slice(&chunk[..read]);
    }
    let Some(end) = head.windows(4).position(|window| window == b"\r\n\r\n") else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "the request has no header end",
        ));
    };
    let headers = String::from_utf8_lossy(&head[..end]).into_owned();
    let mut length = 0usize;
    for line in headers.lines() {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if name.trim().eq_ignore_ascii_case("content-length") {
            length = value.trim().parse().unwrap_or(0);
        }
    }
    let mut body = head[end + 4..].to_vec();
    while body.len() < length {
        let read = stream.read(&mut chunk)?;
        if read == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..read]);
    }
    Ok((headers, body))
}

/// A collector this test owns: a listener on port 0, a thread that answers
/// every request with an empty 200 and hands the body back. The answer is
/// enough for the exporter - it does not read the body it is sent - and the
/// body is what the assertion reads.
fn otlp_sink() -> (SocketAddr, Receiver<Vec<u8>>) {
    let (tx, rx) = sync_channel::<Vec<u8>>(4);
    let listener = must(TcpListener::bind("127.0.0.1:0"), "a free port on the loopback");
    let addr = must(listener.local_addr(), "the bound address");
    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            match read_one_request(&mut stream) {
                Ok((_headers, body)) => {
                    let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    let _ = stream.flush();
                    if tx.send(body).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });
    (addr, rx)
}

/// One console run: the probe as a child of this test binary with `RUST_LOG`
/// set to `rust_log` (`None` leaves it unset) and the OTLP endpoint of a
/// listener this test owns. Answers the child's console - stdout and stderr
/// together, since neither may carry a line the filter dropped - and the body
/// of the batch the child exported.
fn console_run(rust_log: Option<&str>) -> (String, Vec<u8>) {
    let (addr, rx) = otlp_sink();
    let exe = must(std::env::current_exe(), "this test binary");
    let mut command = Command::new(exe);
    command
        .arg("tm11_console_probe")
        .arg("--exact")
        .arg("--nocapture")
        .env("TM11_PROBE", "1")
        .env("TM11_PROBE_ENDPOINT", format!("http://{addr}/v1/traces"));
    match rust_log {
        Some(value) => {
            command.env("TM11_PROBE_RUST_LOG", value);
        }
        None => {
            command.env_remove("TM11_PROBE_RUST_LOG");
        }
    }
    let output = must(command.output(), "the probe child runs");
    assert!(
        output.status.success(),
        "the probe child did not succeed: stdout {:#?} stderr {:#?}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let console = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let body = rx
        .recv_timeout(BATCH_TIMEOUT)
        .unwrap_or_else(|err| panic!("no batch reached the collector this test owns: {err}; console {console}"));
    (console, body)
}

/// Does the batch carry the probe's span?
fn exports(body: &[u8]) -> bool {
    body.windows(SPAN_NAME.len()).any(|window| window == SPAN_NAME)
}

/// `RUST_LOG=warn`: the console keeps warn and above and drops the info and
/// debug lines, and the TM11 span is STILL exported - a quiet console must not
/// mean a silent collector.
#[test]
fn rust_log_warn_keeps_the_console_quiet_and_the_span_exported() {
    let (console, body) = console_run(Some("warn"));
    assert!(
        console.contains(WARN_LINE),
        "a warn line is printed under RUST_LOG=warn: {console}"
    );
    assert!(
        !console.contains(INFO_LINE),
        "an info line is NOT printed under RUST_LOG=warn: {console}"
    );
    assert!(
        !console.contains(DEBUG_LINE),
        "a debug line is NOT printed under RUST_LOG=warn: {console}"
    );
    assert!(
        exports(&body),
        "the TM11 span is exported although RUST_LOG=warn dropped it from the console; \
         the batch was {} bytes",
        body.len()
    );
}

/// `RUST_LOG` unset: start-up's own default (`info`) prints the info line and
/// not the debug line - the console behaves exactly as it did before the
/// filters moved, which is the integrator's condition.
#[test]
fn rust_log_unset_prints_info_and_not_debug() {
    let (console, _body) = console_run(None);
    assert!(
        console.contains(INFO_LINE),
        "an info line IS printed with RUST_LOG unset: {console}"
    );
    assert!(
        !console.contains(DEBUG_LINE),
        "a debug line is NOT printed with RUST_LOG unset: {console}"
    );
    assert!(
        console.contains(WARN_LINE),
        "a warn line is printed with RUST_LOG unset: {console}"
    );
}

/// `RUST_LOG=info`: the same console as the unset case, spelled out.
#[test]
fn rust_log_info_prints_info_and_not_debug() {
    let (console, _body) = console_run(Some("info"));
    assert!(
        console.contains(INFO_LINE),
        "an info line IS printed under RUST_LOG=info: {console}"
    );
    assert!(
        !console.contains(DEBUG_LINE),
        "a debug line is NOT printed under RUST_LOG=info: {console}"
    );
    assert!(
        console.contains(WARN_LINE),
        "a warn line is printed under RUST_LOG=info: {console}"
    );
}
