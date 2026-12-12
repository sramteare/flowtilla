//! TM10b-2b-1 round 3: the "srv" tee gets its OWN filter. Python's tee copies
//! only the process's OWN prints into the log ring - `serve/server.py` 609-611
//! wraps `sys.stdout`/`sys.stderr` in `TeeStream`, and `TeeStream` (basalt @
//! 0db0a4faa `serve/util/logbuf.py` 66-81) adds each complete line the process
//! prints to the buffer as `"srv"`. A dependency's warning (a failing OTLP
//! export, a hyper error) is therefore NOT flowtilla's own print and must not
//! reach `/api/logs`: only flowtilla's own crates, at INFO and above.
//!
//! These tests install the REAL subscriber through
//! [`flowtilla_server::startup::init_telemetry_with`] with the tee wired to a
//! channel, and check exactly that contract. Each test is its own process under
//! nextest, so each may install the global subscriber.

use std::sync::mpsc;
use std::sync::Arc;

use flowtilla_server::startup::init_telemetry_with;
use flowtilla_server::telemetry::logs::{LineSink, LogLine, TracingLogLayer};

/// Install the global subscriber with the "srv" tee feeding a channel, and hand
/// back the receiving end. The sink must not block (a logging layer must not
/// hold up the caller), so it uses a plain unbounded `send` on a channel the
/// test drains right after; the install happens once per fresh process.
fn install_tee() -> mpsc::Receiver<LogLine> {
    let (tx, rx) = mpsc::channel::<LogLine>();
    let sink: LineSink = Arc::new(move |line: LogLine| {
        let _ = tx.send(line);
    });
    assert!(
        init_telemetry_with(|_| None, Some(TracingLogLayer::new(sink))).is_ok(),
        "the first install in a fresh process must succeed"
    );
    rx
}

/// (a) The tee must NOT raise the subscriber's global max level. With
/// `RUST_LOG` unset the console filter is `info`, so `LevelFilter::current()`
/// stays `INFO`. An unfiltered tee layer raises the registry's max level to
/// `TRACE`, which would make every `trace!`/`debug!` of hyper, h2, tokio and
/// reqwest live.
#[test]
fn a_level_filter_current_is_info() {
    let _rx = install_tee();
    assert_eq!(
        tracing::level_filters::LevelFilter::current(),
        tracing::level_filters::LevelFilter::INFO,
        "the tee's filter must keep the global max level at INFO"
    );
}

/// (b) A dependency's events reach NOTHING in the sink. hyper's `trace`, h2's
/// `debug` and an OTLP exporter's `warning` are not flowtilla's own prints, so
/// Python's tee never copies them and neither may this one.
#[test]
fn b_dependency_targets_reach_nothing() {
    let rx = install_tee();
    tracing::trace!(target: "hyper::proto::h1", "x");
    tracing::debug!(target: "h2::codec", "x");
    tracing::warn!(target: "opentelemetry_otlp::exporter", "export failed");
    let lines: Vec<LogLine> = rx.try_iter().collect();
    assert!(
        lines.is_empty(),
        "a dependency's trace/debug/warn must not reach the ring, got {lines:?}"
    );
}

/// (c) flowtilla's OWN INFO and WARN events reach the sink as the `[server]`
/// lines Python's tee would have added: an `info!` as `[server] hello` and a
/// `warn!` as `[server] warning: w` (the marker `serve/util/loglevel.py` reads).
/// The tee's rule is a PREFIX rule, so the two extra targets below reach it too:
/// `flowtilla_future::x` stands in for a `flowtilla_*` crate added later, and
/// `flowtillaish` is NOT a flowtilla crate but starts with the prefix - the
/// rule's known edge, harmless since no dependency is named `flowtilla*`.
#[test]
fn c_flowtilla_info_and_warn_reach_the_sink() {
    let rx = install_tee();
    tracing::info!(target: "flowtilla_server::routes", "hello");
    tracing::warn!(target: "flowtilla", "w");
    tracing::info!(target: "flowtilla_future::x", "future");
    tracing::info!(target: "flowtillaish", "no");
    let lines: Vec<LogLine> = rx.try_iter().collect();
    let texts: Vec<&str> = lines.iter().map(|l| l.text.as_str()).collect();
    assert_eq!(
        texts,
        ["[server] hello", "[server] warning: w", "[server] future", "[server] no"],
        "flowtilla's own INFO and WARN reach the sink, prefixed and marked; the prefix rule carries a future flowtilla_* crate and the flowtillaish edge too"
    );
    assert!(lines.iter().all(|l| l.src == "srv"), "the server source");
}

/// (d) flowtilla's OWN DEBUG event reaches nothing: the tee admits flowtilla
/// targets at INFO and up only, so a `debug!` inside the server's own crates is
/// dropped (Python's ring holds stream output the server never writes at DEBUG).
#[test]
fn d_flowtilla_debug_reaches_nothing() {
    let rx = install_tee();
    tracing::debug!(target: "flowtilla_server::x", "d");
    let lines: Vec<LogLine> = rx.try_iter().collect();
    assert!(
        lines.is_empty(),
        "a flowtilla debug! must not reach the ring, got {lines:?}"
    );
}
