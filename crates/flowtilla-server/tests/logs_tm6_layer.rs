//! TM6, the `tracing` layer: it turns each event's MESSAGE into one
//! `[server] ...` line handed to a caller-supplied non-blocking sink -
//! WARN/ERROR events carry the marker `serve/util/loglevel.py` 8-10 reads
//! (`[server] warning: ` / `[server] error: `), and the layer NEVER blocks
//! the caller: a full sink drops the event.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::sync::mpsc::{sync_channel, SyncSender, TryRecvError};
use std::sync::Arc;
use std::time::Duration;

use flowtilla_server::telemetry::logs::{LogLine, LogRing, TracingLogLayer};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::registry::Registry;

/// The layer's sink may not block, so the capture is a SYNC channel with a
/// capacity no test fills: `try_send` always lands and never poisons or
/// locks anything.
type Captured = Arc<SyncSender<LogLine>>;

fn subscriber_to(capture: &Captured) -> impl tracing::Subscriber {
    let capture = capture.clone();
    let sink: flowtilla_server::telemetry::logs::LineSink = Arc::new(move |line: LogLine| {
        let _ = capture.try_send(line);
    });
    Registry::default().with(TracingLogLayer::new(sink))
}

/// An event of INFO level and above becomes `add("srv", ...)` material: the
/// message text with the `[server] ` prefix, and WARN/ERROR with Python's
/// level marker so `server_level` reads them (loglevel.py 8-10, 24). DEBUG
/// and TRACE are dropped: Python's ring holds stream output - `TeeStream`,
/// `tail_file`, `stderr_sink` (logbuf.py 69-81, 141-172; server.py 488) -
/// and the server writes none at those levels, so the layer must not invent
/// `[server] ` lines Python never had.
#[test]
fn logs_tm6_events_become_srv_lines_in_the_sink() {
    let (tx, rx) = sync_channel::<LogLine>(64);
    let capture: Captured = Arc::new(tx);
    let subscriber = subscriber_to(&capture);
    tracing::subscriber::with_default(subscriber, || {
        tracing::info!(target: "flowtilla_server", "plain {}", 7);
        tracing::warn!(target: "flowtilla_server", "careful");
        tracing::error!(target: "flowtilla_server", "boom");
        tracing::debug!(target: "flowtilla_server", "quiet");
        tracing::trace!(target: "flowtilla_server", "tracier");
    });
    let lines: Vec<LogLine> = rx.try_iter().collect();
    let texts: Vec<&str> = lines.iter().map(|l| l.text.as_str()).collect();
    assert_eq!(
        texts,
        ["[server] plain 7", "[server] warning: careful", "[server] error: boom",],
        "INFO and above reach the sink; DEBUG and TRACE never do"
    );
    assert!(lines.iter().all(|l| l.src == "srv"), "the server source");
}

/// The marker survives the ring: a WARN event ends up as a `warn` entry
/// whose message has lost the `[server] ` prefix, and an ERROR as `err` -
/// exactly how the Python's own `[server] ` lines are read
/// (loglevel.py 24, 58-61; the prefix strip is logbuf.py 42).
#[tokio::test]
async fn logs_tm6_marker_lines_carry_the_python_server_levels() {
    let (ring, ring_task) = LogRing::new();
    tokio::spawn(ring_task.run());
    let shared = ring.clone();
    let sink: flowtilla_server::telemetry::logs::LineSink = Arc::new(move |line: LogLine| {
        shared.add(line.src, &line.text, 7.0);
    });
    let subscriber = Registry::default().with(TracingLogLayer::new(sink));
    tracing::subscriber::with_default(subscriber, || {
        tracing::warn!(target: "flowtilla_server", "careful");
        tracing::error!(target: "flowtilla_server", "boom");
        tracing::info!(target: "flowtilla_server", "plain");
    });
    let entries = ring.since(0, 10).await.0;
    let read: Vec<(&str, &str)> = entries.iter().map(|e| (e.lvl.as_str(), e.msg.as_str())).collect();
    assert_eq!(
        read,
        [("warn", "warning: careful"), ("err", "error: boom"), ("info", "plain"),],
        "only the `[server] ` prefix comes off (logbuf.py 42)"
    );
}

/// The layer takes the MESSAGE and nothing else: an event with fields but
/// no message sends nothing.
#[test]
fn logs_tm6_an_event_without_a_message_field_is_not_sent() {
    let (tx, rx) = sync_channel::<LogLine>(64);
    let capture: Captured = Arc::new(tx);
    let subscriber = subscriber_to(&capture);
    tracing::subscriber::with_default(subscriber, || {
        tracing::info!(target: "flowtilla_server", foo = 7, "named thing bar = 1");
        // Both events carry the server target: the message-less one must be
        // dropped for having no message, not for its target.
        tracing::warn!(target: "flowtilla_server", foo = 8);
    });
    let lines: Vec<LogLine> = rx.try_iter().collect();
    assert_eq!(lines.len(), 1, "only the event with a message");
    assert_eq!(lines[0].text, "[server] named thing bar = 1");
}

/// The layer carries the SERVER's own events only: Python's ring receives
/// `[server] ` lines through the server's stdout/stderr tee alone
/// (`basalt @ 0db0a4faa serve/server.py 610-611`), never a dependency's log,
/// so a `tracing` layer over the whole subscriber must drop events whose
/// target is not the server's. The fixture moves every class: three
/// dependency targets excluded (nested `hyper::proto`, exact `tower`, short
/// `h2`) and two server targets included (exact `flowtilla_server`, nested
/// `flowtilla_server::routes`).
#[test]
fn logs_tm6_the_layer_carries_only_flowtilla_targets() {
    let (tx, rx) = sync_channel::<LogLine>(64);
    let capture: Captured = Arc::new(tx);
    let subscriber = subscriber_to(&capture);
    tracing::subscriber::with_default(subscriber, || {
        tracing::info!(target: "hyper::proto", "dependency nested");
        tracing::info!(target: "tower", "dependency exact");
        tracing::info!(target: "h2", "dependency short");
        tracing::info!(target: "flowtilla_server", "server own");
        tracing::info!(target: "flowtilla_server::routes", "server nested");
    });
    let lines: Vec<LogLine> = rx.try_iter().collect();
    let texts: Vec<&str> = lines.iter().map(|l| l.text.as_str()).collect();
    assert_eq!(
        texts,
        ["[server] server own", "[server] server nested"],
        "exactly the two flowtilla lines, in order; the three dependency events never reach the sink"
    );
}

/// The sink contract is non-blocking, and a bounded sink full to the brim
/// proves it: the event is dropped, the caller returns, and the queued
/// lines are untouched.
#[test]
fn logs_tm6_a_full_sink_drops_the_event_and_the_caller_returns() {
    let (tx, rx) = sync_channel::<LogLine>(1);
    tx.send(LogLine {
        src: "srv",
        text: "queued first".to_string(),
    })
    .expect("an empty channel takes one");
    let sink: flowtilla_server::telemetry::logs::LineSink = Arc::new(move |line: LogLine| {
        let _ = tx.try_send(line);
    });
    let subscriber = Registry::default().with(TracingLogLayer::new(sink));
    tracing::subscriber::with_default(subscriber, || {
        tracing::warn!("dropped");
        tracing::warn!("dropped too");
    });
    assert_eq!(rx.try_recv().expect("the queued line stands").text, "queued first");
    // The subscriber died with `with_default`, so an empty channel reads as
    // Empty while it lives and Disconnected after: neither may hold an event.
    assert!(
        matches!(rx.try_recv(), Err(TryRecvError::Empty | TryRecvError::Disconnected)),
        "the full sink dropped both events"
    );
}

/// Events from a multi-thread runtime reach the layer and a full bounded
/// sink without blocking any caller: every task returns and the channel
/// holds only what it had room for (design: the layer only SENDS).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn logs_tm6_events_from_a_multithread_runtime_never_block_on_a_full_sink() {
    let (tx, rx) = sync_channel::<LogLine>(4);
    for i in 0..4 {
        tx.send(LogLine {
            src: "srv",
            text: format!("pre-filled {i}"),
        })
        .expect("an empty channel takes four");
    }
    let sink: flowtilla_server::telemetry::logs::LineSink = Arc::new(move |line: LogLine| {
        let _ = tx.try_send(line);
    });
    let layer = TracingLogLayer::new(sink);
    let mut handles = Vec::new();
    for n in 0..16 {
        let layer = layer.clone();
        handles.push(tokio::spawn(async move {
            let subscriber = Registry::default().with(layer);
            tracing::subscriber::with_default(subscriber, || {
                for i in 0..200 {
                    tracing::warn!("task {n} tick {i}");
                }
            });
        }));
    }
    for handle in handles {
        tokio::time::timeout(Duration::from_secs(10), handle)
            .await
            .expect("every caller returned without blocking")
            .expect("no task panicked");
    }
    let received: Vec<String> = rx.try_iter().map(|l| l.text).collect();
    assert_eq!(
        received.len(),
        4,
        "3200 events over a full 4-slot sink: all 3200 dropped, none blocked"
    );
    assert_eq!(received[0], "pre-filled 0");
}
