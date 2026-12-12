//! TM10b-2b-1 (lane F): lane F's own code for the four live routes - the
//! `load_progress` port and the log ring's `"srv"` sink.
//!
//! Python: `basalt @ 0db0a4faa serve/engine/progress.py` 427-435
//! (`load_progress`, the engine tail's `skip` of `serve/server.py` 484) and
//! `serve/util/logbuf.py` 30-42 with 32 (`LogBuffer.add` reads `time.time()`
//! itself, so a caller never stamps a line).
//!
//! The goldens of the routes themselves live in
//! `tests/data/live_routes_tm10b2b/goldens.json` and are replayed by
//! `live_routes_tm10b2b.rs`; this file is the unit level of the two pieces
//! those routes are wired from.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use flowtilla_hw::fake::FakeHardware;
use flowtilla_server::telemetry::logs::{load_progress, LogLine, LogRing, ENGINE_TAIL_POLL};
use flowtilla_server::telemetry::monitor::{MonitorConfig, MonitorRing, RECORDS};
use flowtilla_server::telemetry::{Telemetry, TelemetryBoot};
use serde_json::json;

/// One rounding step of the ring's stamp: `add` rounds `time.time()` to three
/// decimals (`serve/util/logbuf.py` 32), so a stamp sits within half a
/// thousandth of a second of the instant it was read at.
const ROUNDING: f64 = 0.001;

/// The hub's inbox bound the tests start with: room for one query at a time.
const CAP: usize = 64;

/// This instant in unix seconds, the figure a ring stamp carries.
fn stamp() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |since| since.as_secs_f64())
}

/// One case of the `load_progress` port: the line, the answer the reference
/// gives for it, and the class of input the line stands for.
type Case = (&'static str, Option<(&'static str, i64, i64)>, &'static str);

/// The classes are the whole of what the port must sort: the eight it must
/// ANSWER a bar for (a weights bar, an n-gram bar, a signed figure, a negative
/// figure, a leading zero, an underscore between digits, whitespace runs, a
/// Unicode separator) and the ten it must answer `None` for. Every case below
/// is one of those, so the counts the test asserts are the counts of the
/// classes, not of the file.
const CASES: [Case; 18] = [
    ("basalt load: weights 1 4", Some(("weights", 1, 4)), "a weights bar"),
    ("basalt load: ngram 2 2", Some(("ngram", 2, 2)), "an n-gram bar"),
    ("basalt load: weights +3 4", Some(("weights", 3, 4)), "a signed figure"),
    (
        "basalt load: weights -1 4",
        Some(("weights", -1, 4)),
        "a negative figure",
    ),
    ("basalt load: weights 07 4", Some(("weights", 7, 4)), "a leading zero"),
    (
        "basalt load: weights 1_0 4",
        Some(("weights", 10, 4)),
        "an underscore between digits",
    ),
    (
        "basalt  load:\tweights   1   4",
        Some(("weights", 1, 4)),
        "whitespace runs",
    ),
    (
        "basalt load:\u{1f}weights 1 4",
        Some(("weights", 1, 4)),
        "a Unicode separator (U+001F, whitespace to Python)",
    ),
    ("real engine line", None, "a line that is not a load line"),
    ("load: weights 1 4", None, "a load line with no `basalt` tag"),
    (
        "basalt load: cache weights 1 4",
        None,
        "a target that is neither `weights` nor `ngram`",
    ),
    ("basalt load: weights 1", None, "too few fields"),
    ("basalt load: kv weights 1 4 2", None, "too many fields"),
    ("basalt load: weights x 4", None, "a figure that is not an integer"),
    ("basalt load: weights 1_ 4", None, "a trailing underscore"),
    ("basalt load: weights _1 4", None, "a leading underscore"),
    ("basalt load: weights 1__0 4", None, "a doubled underscore"),
    ("basalt load: weights - 4", None, "a bare sign"),
];

/// Every case answers what the reference answers, and the two classes are
/// counted: eight lines carry a bar, ten carry none.
#[test]
fn load_progress_answers_every_golden_line_and_counts_its_classes() {
    let mut bars = 0;
    let mut none = 0;
    for (line, want, class) in CASES {
        let got = load_progress(line);
        if let Some((target, done, total)) = want {
            bars += 1;
            let got = got.as_ref().map(|(held, done, total)| (held.as_str(), *done, *total));
            assert_eq!(got, Some((target, done, total)), "{class}: {line:?} answered {got:?}");
        } else {
            none += 1;
            assert_eq!(got, None, "{class}: {line:?} answered {got:?}");
        }
    }
    assert_eq!(bars, 8, "the eight classes that carry a bar");
    assert_eq!(none, 10, "the ten classes that carry none");
    assert_eq!(bars + none, CASES.len(), "every case is in one of the two classes");
}

/// The tail's poll is Python's `poll_s` default
/// (`serve/util/logbuf.py` 141: `poll_s: float = 0.25`), which the server's
/// own tail thread runs on (`serve/server.py` 482-485 pass no `poll_s`).
#[test]
fn the_engine_tail_polls_every_quarter_second() {
    assert_eq!(ENGINE_TAIL_POLL, Duration::from_millis(250));
}

/// The ring's sink is what the start-up wires the `"srv"` tee to
/// (`serve/server.py` 609-611): a line handed to it reaches the ring from its
/// own source, stamped with the instant the sink was called - the Python's
/// `add` reads `time.time()` itself (`serve/util/logbuf.py` 32), so a caller
/// never supplies a stamp.
#[tokio::test]
async fn the_ring_sink_adds_a_line_from_its_own_source_with_this_instant() {
    let (ring, task) = LogRing::with_instance("tm10b2b1-sink");
    tokio::spawn(task.run());
    let sink = ring.sink();
    let before = stamp();
    sink(LogLine {
        src: "srv",
        text: "[server] ready http://x/v1".to_owned(),
    });
    let after = stamp();
    let (lines, last) = ring.since(0, 10).await;
    assert_eq!(last, 1, "the sink's line is the ring's first");
    let line = lines
        .first()
        .unwrap_or_else(|| panic!("the sink's line reached the ring"));
    assert_eq!(line.id, 1);
    assert_eq!(line.src, "srv");
    assert_eq!(line.msg, "ready http://x/v1", "the `[server] ` prefix is dropped");
    // The Python's `add` rounds its own `time.time()` to three decimals
    // (logbuf.py 32), so the stamp sits within one rounding step of the two
    // readings around the call - never 0, which is what a caller's stamp would
    // have to be to be wrong here.
    assert!(
        line.t >= before - ROUNDING && line.t <= after + ROUNDING,
        "the stamp is this instant, not a caller's: {} outside [{before}, {after}]",
        line.t
    );
}

/// The sink is a shared, thread-safe handle: the tracing layer calls it from
/// wherever an event was recorded, so it must outlive the caller's borrow of
/// the ring and be sendable to another task.
#[tokio::test]
async fn the_ring_sink_is_sendable_and_outlives_its_caller() {
    let (ring, task) = LogRing::with_instance("tm10b2b1-sink-shared");
    tokio::spawn(task.run());
    let sink = ring.sink();
    let handle: Arc<dyn Fn(LogLine) + Send + Sync> = Arc::new(move |line: LogLine| sink(line));
    let worker = tokio::spawn(async move {
        handle(LogLine {
            src: "eng",
            text: "engine line".to_owned(),
        });
    });
    worker
        .await
        .unwrap_or_else(|err| panic!("the task that used the sink ends: {err}"));
    let (lines, last) = ring.since(0, 10).await;
    assert_eq!(last, 1);
    assert_eq!(
        lines.first().map(|line| line.src.as_str()),
        Some("eng"),
        "the line kept the source its caller named"
    );
}
/// (b) The hub owns the monitor rings. `Telemetry::start` keeps its one-argument
/// shape - a hub with no ring - and its sibling takes them, so the boot the
/// server makes and the boot a test makes differ only in the rings.
#[tokio::test]
async fn the_hub_answers_a_gather_over_the_rings_it_owns() {
    let (handle, thread) = Telemetry::start_with_monitors(CAP, vec![ring("model-a"), ring("model-b")]);
    let hub = handle.monitor_hub();
    let answer = hub
        .gather(None)
        .await
        .unwrap_or_else(|| panic!("the hub answers a gather"));
    assert_eq!(
        answer,
        json!({"requests": [], "in_flight": 0, "capacity": 2 * RECORDS}),
        "one list, no request served, nothing in flight, `RECORDS` per model"
    );
    assert_eq!(
        hub.gather(Some("nope".to_owned())).await,
        None,
        "an id no ring holds is no record"
    );
    assert_eq!(hub.clear().await, json!({"remaining": 0}), "nothing to clear");
    assert!(thread.shutdown(), "the hub joins cleanly");
}

/// `Telemetry::start` is unchanged: a hub with no ring answers as over no model
/// at all, which is what the app's fallback answers too.
#[tokio::test]
async fn the_plain_start_has_no_monitor_ring() {
    let (handle, thread) = Telemetry::start(CAP);
    let hub = handle.monitor_hub();
    assert_eq!(
        hub.gather(None).await,
        Some(json!({"requests": [], "in_flight": 0, "capacity": 0})),
        "no model, so no capacity"
    );
    assert_eq!(hub.clear().await, json!({"remaining": 0}));
    assert!(thread.shutdown(), "the hub joins cleanly");
}

/// A query that cannot reach the hub - the send fails, or the hub ended and
/// dropped the reply - is answered as over no model, never as an error: the
/// routes answer what the Python's `gather`/`clear` answer over an empty
/// `services` (`serve/monitor.py` 325-341).
#[tokio::test]
async fn a_query_to_an_ended_hub_answers_as_over_no_model() {
    let (handle, thread) = Telemetry::start_with_monitors(CAP, vec![ring("model-a")]);
    let hub = handle.monitor_hub();
    assert!(thread.shutdown(), "the hub joins cleanly");
    assert_eq!(
        hub.gather(None).await,
        Some(json!({"requests": [], "in_flight": 0, "capacity": 0})),
        "the ended hub's gather is the empty-model gather"
    );
    assert_eq!(hub.gather(Some("nope".to_owned())).await, None);
    assert_eq!(hub.clear().await, json!({"remaining": 0}));
}

/// The boot the server makes takes its rings the same way: one per configured
/// model, and the hub it hands out reads them.
#[test]
fn the_boot_takes_the_rings_it_is_given() {
    let hardware = Arc::new(FakeHardware::new());
    let boot = TelemetryBoot::start_with_monitors(
        CAP,
        hardware,
        Vec::new(),
        PathBuf::from("/"),
        Duration::from_millis(50),
        Duration::from_millis(500),
        vec![ring("model-a")],
    );
    let hub = boot.handle.monitor_hub();
    let answer = tokio::runtime::Builder::new_current_thread().build().map_or_else(
        |err| panic!("a runtime for one query: {err}"),
        |runtime| runtime.block_on(hub.gather(None)),
    );
    assert_eq!(
        answer,
        Some(json!({"requests": [], "in_flight": 0, "capacity": RECORDS}))
    );
    assert!(boot.shutdown(), "the boot ends cleanly");
}

/// One model's ring: the storage the hub owns, empty as a server that has
/// served nothing starts.
fn ring(model: &str) -> MonitorRing {
    MonitorRing::new(json!(model), MonitorConfig::default())
}
