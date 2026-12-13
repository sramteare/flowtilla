//! TM10b-2b-2 B1 (lane F): `POST /api/pricing` on the SHOWN model, gated in
//! Python's order, replayed against the goldens of the real Python server.
//!
//! Python: `basalt @ 0db0a4faa serve/handler.py` 618-729 - the `do_POST`
//! gates in order (the `starting_guard` decorator 142-148, `_authorized`
//! 453-462, the `/v1` page check 301-320, the `OWN_PAGE_ROUTES` own-page check
//! 71-86 over `_own_page` 1016-1031), the control body (656-660, the 413/400 of
//! 46 and 291-295), and the route itself (705-730): the four price fields and
//! the three refusals of a bad price (710-719), `float(v)` (719), `_save_totals`
//! with the RAW cache rates (724-725 over `serve/service.py` 326-345), the
//! reply's `{"since", "requests", **totals}` (726). The shown model is
//! `Router.shown()` (`serve/router.py` 748-754), read here through the router's
//! telemetry view - the one source TM10b-2a added - never re-derived.
//!
//! The goldens are `tests/data/pricing_tm10b2b2/goldens.json`, written by
//! `tools/pricing_fixtures.py` from the real reference tree and never edited by
//! hand. The file is ONE continuous session over one server per totals file:
//! session A (the seeded `pricing-totals.json`) carries the P1 pricing cases,
//! the G1 gates and the API-key 401; session B (no totals file) carries the
//! three P1B cases. This test walks the steps in order over one router handle
//! (its shown model is the session's model) and one `TotalsRegistry` per
//! session, so the pricing state and the totals file evolve exactly as the
//! Python's did. A case the Rust does not answer as the golden does is a
//! FINDING for the report, never a reason to touch the golden.
//!
//! Two steps of session A are not pricing cases but ride the replay anyway:
//! the `api-key` step (a start-up setting the app is rebuilt around, as
//! `tests/live_routes_tm10b2b.rs` rebuilds around a key) and the
//! `G1-same-reset` step - the session's one totals reset, which zeroes the
//! counters the later pricing cases' `totals_file_after` records (requests 0,
//! the prices kept). The reset step rides this replay because the pricing
//! state depends on it; the reset's own gates and core path are TM10b-2b-2 B2's
//! (`the_totals_reset_goldens_replay` below replays every `/api/totals-reset`
//! case). The `S1-*` `Router.shown` cases are out of this file's scope and are
//! skipped, counted, and named in the report.
//!
//! Because the gated reset handler sends the registry's ticket to the router
//! core and awaits the core's effect at the accounting seam, the rig spawns the
//! router with the session's registry AS its accounting hook and attaches the
//! router to it - the `tests/totals_reset_tm10b2a.rs` rig's wiring. Without
//! the seam the ticket is never taken and the keeper answers the 503 of a
//! reset that was never asked for.
//!
//! One case is a recorded difference, not a finding: `P1-refuse-nan` sends the
//! raw body `{"cost_input_per_million": NaN}`, which Python's `json.loads`
//! accepts and the handler refuses with the finite-number sentence
//! (`serve/handler.py` 715-716), while `serde_json` refuses the literal first
//! and the route answers `serde_json`'s parse error. The 400 status and the error
//! shape are the reference's; the sentence is pinned here exactly as
//! `tests/totals_tm4_route.rs` pins it for the same body on the same route
//! (`the_body_literals_serde_json_refuses_keep_the_400`). Changing the route to
//! answer the Python sentence would break that test, so the difference stays.
//!
//! The two wall-clock fields are normalised in the golden (`since` -> `<time>`,
//! the run dir's path -> `<run>`); they are compared as "present, right type"
//! and everything else - the key order of every object included - must be equal.
//!
//! Every request goes over a real `TcpListener` on port 0 with a hand-written
//! HTTP/1.1 client (`Connection: close`), so no test timeout is what makes a
//! read succeed.
//!
//! The start-up gate gets its own test below: the goldens' servers are all up
//! (their `Router.shown()` answers), so no golden case makes the gate fire, and
//! the plant that drops the gate is judged by `the_starting_gate_answers_the_
//! startup_503` - a rig whose model never registers, the state the gate exists
//! for (rule R5.1: `shown()` runs first, the start-up 503 with `Retry-After`
//! while nothing is registered). B2's gated reset handler gets the same test
//! for its own route: `the_totals_reset_starting_gate_answers_the_startup_503`.

#[path = "support/pricing_rig.rs"]
mod rig;

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::http::{header, HeaderMap};
use flowtilla_router::api::{Checked, Config, Hooks, ModelId, RouterHandle, Setup, SlotEntry, Views};
use flowtilla_server::routes::pricing::{gated_router as pricing_router, PricingRoutes};
use flowtilla_server::routes::{app, ServerConfig};
use flowtilla_server::telemetry::live_input::{TotalsRegistry, TotalsSetup};
use flowtilla_server::telemetry::totals::CliPrices;
use rig::{method_not_found, router_over, serve, serve_session, session_registry, snapshot, CONTROL_WAIT, MODEL};
use serde_json::{json, Value};

/// The goldens, generated by `tools/pricing_fixtures.py`.
const GOLDENS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/pricing_tm10b2b2/goldens.json");

/// The placeholder of the wall-clock fields (`since`).
const TIME: &str = "<time>";
/// The placeholder of the run dir's absolute path (`<run>/relative`).
const RUN: &str = "<run>";
/// The fewest `/api/pricing` cases the golden must carry for this replay to
/// mean anything: the 21 P1, the 3 P1B and the 6 G1-*-pricing cases.
const MIN_PRICING_CASES: usize = 30;
/// The fewest `/api/totals-reset` cases the golden must carry for the B2
/// replay to mean anything: the 6 G1-*-reset gate cases of session A and the
/// 4 R1-* cases of sessions C and B (the count the goldens carry today).
const MIN_RESET_CASES: usize = 10;
/// The bound of one request's answer. The registry's real bound on a reset
/// answer is `outer_cap()` = `TOTALS_RESET_DEADLINE` (120 s) + `RESET_BOUND`
/// (35 s) = 155 s - but the harness's `slow-timeout` (`.config/nextest.toml`:
/// terminated after 4 x 30 s = 120 s) ends a test BEFORE that bound, so this
/// bound is the one that must fire first: a plant that skips the send to the
/// core fails as this read's timeout (the brief's "503-after-bound case or a
/// timeout" - the timeout), never a harness termination. A healthy answer is
/// milliseconds; this only bounds a hang.
const READ_WAIT: Duration = Duration::from_secs(20);
/// `serde_json`'s sentence for the NaN literal of `P1-refuse-nan`, pinned by
/// `tests/totals_tm4_route.rs` (`serde_refusal("nan")`) for the same body on
/// the same route.
const SERDE_NAN: &str = "expected value at line 1 column 28";
/// The key the two start-up tests carry: F1's order is proved on a KEYED
/// server, where the key gate (`_authorized`, `serve/handler.py` 619) has
/// something to refuse before the start-up gate ever runs.
const STARTUP_KEY: &str = "tm10b2b2-fix1-startup-key";
/// The shown-model test's two models. ALPHA is configured FIRST (the plant's
/// `cfg.models[0]`); BETA is registered FIRST in the start-up registry, so
/// BETA is the front - the model the router SHOWS (`serve/router.py` 706-708:
/// `add_service` sets `_front` only while it is None, the first registration,
/// never the config's first). The shown name (beta) therefore differs from the
/// first configured name (alpha), which is what F3 pins.
const ALPHA: &str = "alpha";
const BETA: &str = "beta";

/// The goldens document.
fn goldens() -> Value {
    let text = fs::read_to_string(GOLDENS).unwrap_or_else(|err| panic!("the goldens read: {err}"));
    serde_json::from_str(&text).unwrap_or_else(|err| panic!("the goldens are JSON: {err}"))
}

/// This instant in unix seconds, the `now` the registries start at.
fn stamp() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| i64::try_from(since.as_secs()).unwrap_or(0))
}

/// Write one golden `totals-seed` step's file: the contents as pretty JSON,
/// as the reference's start-up seed wrote them.
fn seed_file(dir: &Path, step: &Value) {
    let name = step["file"]
        .as_str()
        .unwrap_or_else(|| panic!("the seed step carries its file"));
    let contents = step["contents"]
        .as_object()
        .unwrap_or_else(|| panic!("the seed step carries its contents"));
    let text = serde_json::to_string_pretty(&Value::Object(contents.clone()))
        .unwrap_or_else(|err| panic!("the seed writes: {err}"));
    fs::write(dir.join(name), text).unwrap_or_else(|err| panic!("the seed file {name} writes: {err}"));
}

/// Drop the entries of processes that are GONE, so the per-process scratch
/// tree does not pile up across runs (the `live_routes_tm10b2b.rs` rule). An
/// entry is dropped only when its name is exactly `in-process-<digits>`, the
/// digits parse as a pid that is not this process's, and `/proc/<pid>` does not
/// exist. A name that does not match exactly is never touched, and nothing is
/// dropped when a run ENDS. Pruning is best-effort.
fn prune_dead(parent: &Path) {
    let Ok(entries) = fs::read_dir(parent) else {
        return;
    };
    let own = std::process::id();
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        let Some(digits) = name.strip_prefix("in-process-") else {
            continue;
        };
        let Ok(pid) = digits.parse::<u32>() else {
            continue;
        };
        if pid == own || Path::new(&format!("/proc/{pid}")).exists() {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            let _ = fs::remove_dir_all(&path);
        } else {
            let _ = fs::remove_file(&path);
        }
    }
}

/// A scratch dir of this test under `logs/tmp/` (the task rule: no `/tmp`),
/// carrying THIS process's id: copies of the test run at once in one worktree,
/// and a fixed dir would have each `remove_dir_all` the others' totals files
/// out from under their owners.
fn scratch() -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/tm10b2b2b2");
    prune_dead(&root);
    let dir = root.join(format!("in-process-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap_or_else(|err| panic!("the scratch dir creates: {err}"));
    dir
}

/// One answer: its status, its headers and its whole body.
struct Answer {
    status: u16,
    headers: HeaderMap,
    body: Vec<u8>,
}

/// A socket to the server, with both bounds standing.
fn connect(port: u16) -> TcpStream {
    let socket = TcpStream::connect(("127.0.0.1", port))
        .unwrap_or_else(|err| panic!("the server on port {port} is reached: {err}"));
    socket
        .set_read_timeout(Some(READ_WAIT))
        .unwrap_or_else(|err| panic!("the read bound stands: {err}"));
    socket
        .set_write_timeout(Some(READ_WAIT))
        .unwrap_or_else(|err| panic!("the write bound stands: {err}"));
    socket
}

/// One hand-written HTTP/1.1 request with `Connection: close`, sent on a fresh
/// socket and read to EOF. The socket lives on the blocking pool; every read is
/// bounded by [`READ_WAIT`], which ends the read as a FAILURE, never as a
/// success.
async fn send(port: u16, method: &str, path: &str, headers: &[(&str, &str)], body: &[u8]) -> Answer {
    let mut raw = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUser-Agent: tm10b2b2b2-test\r\n\
         Accept: */*\r\nConnection: close\r\n"
    )
    .into_bytes();
    for (name, value) in headers {
        raw.extend_from_slice(format!("{name}: {value}\r\n").as_bytes());
    }
    if !body.is_empty() {
        raw.extend_from_slice(format!("Content-Length: {}\r\n", body.len()).as_bytes());
    }
    raw.extend_from_slice(b"\r\n");
    raw.extend_from_slice(body);
    let raw_bytes = tokio::task::spawn_blocking(move || {
        let mut socket = connect(port);
        socket
            .write_all(&raw)
            .unwrap_or_else(|err| panic!("the request is written: {err}"));
        let mut data = Vec::new();
        socket
            .read_to_end(&mut data)
            .unwrap_or_else(|err| panic!("the answer reads to its end: {err}"));
        data
    })
    .await
    .unwrap_or_else(|err| panic!("the blocking read ends: {err}"));
    let (status, headers, body) = answer_of(&raw_bytes);
    Answer { status, headers, body }
}

/// Split one answer's bytes into its status, its head's headers and its body.
fn answer_of(raw: &[u8]) -> (u16, HeaderMap, Vec<u8>) {
    let head_end = raw
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map_or(raw.len(), |at| at + 4);
    let head = String::from_utf8_lossy(&raw[..head_end]).into_owned();
    let mut lines = head.lines();
    let status = lines
        .next()
        .and_then(|line| line.split(' ').nth(1))
        .and_then(|code| code.parse().ok())
        .unwrap_or_else(|| panic!("the answer carries a status line: {head:?}"));
    let mut headers = HeaderMap::new();
    for line in lines.skip(1) {
        if let Some((name, value)) = line.split_once(':') {
            if let (Ok(name), Ok(value)) = (
                header::HeaderName::from_bytes(name.trim().as_bytes()),
                header::HeaderValue::from_str(value.trim()),
            ) {
                headers.insert(name, value);
            }
        }
    }
    (status, headers, raw[head_end..].to_vec())
}

/// One golden step's request headers: the `Content-Type` the step records and
/// the `Origin` the golden's convention names - `same` is this server's own
/// address and port (`serve/handler.py` 1023-1026 compares it with the `Host`
/// header), `foreign` the literal evil origin. A step with no `origin` sends no
/// `Origin` header.
fn headers_of(step: &Value, port: u16) -> Vec<(String, String)> {
    let mut headers: Vec<(String, String)> = Vec::new();
    if let Some(content_type) = step["content_type"].as_str() {
        headers.push(("Content-Type".to_owned(), content_type.to_owned()));
    }
    match step["origin"].as_str() {
        Some("same") => headers.push(("Origin".to_owned(), format!("http://127.0.0.1:{port}"))),
        Some("foreign") => headers.push(("Origin".to_owned(), "http://evil.example".to_owned())),
        _ => {}
    }
    headers
}

/// One golden step's body: the `req_oversize` step's `{"<field>": "<filler_len> x"}`
/// (the golden's `body_len` is its byte count, over `CONTROL_BODY_MAX`, so the
/// 413 of `serve/handler.py` 292-293 fires before the body is parsed), else the
/// recorded `req_body` verbatim - `P1-refuse-nan`'s `NaN` rides as raw bytes,
/// which Python's `json.loads` accepts and `json.dumps` never writes.
fn body_of(step: &Value) -> Vec<u8> {
    if let Some(oversize) = step.get("req_oversize").filter(|value| !value.is_null()) {
        let field = oversize["field"]
            .as_str()
            .unwrap_or_else(|| panic!("the oversize step carries its field"));
        let filler: usize = oversize["filler_len"]
            .as_u64()
            .and_then(|len| usize::try_from(len).ok())
            .unwrap_or_else(|| panic!("the oversize step carries its filler length"));
        let body = format!("{{\"{field}\": \"{}\"}}", "x".repeat(filler));
        let announced = oversize["body_len"]
            .as_u64()
            .unwrap_or_else(|| panic!("the oversize step carries its body length"));
        assert_eq!(
            body.len(),
            usize::try_from(announced).unwrap_or(usize::MAX),
            "the oversize body is the golden's {announced} bytes"
        );
        return body.into_bytes();
    }
    step["req_body"].as_str().unwrap_or_default().as_bytes().to_vec()
}

/// The golden against what the Rust answered: the two normalised placeholders
/// are "present, right type", everything else - the key order of every object
/// included - must be equal. `run_dir` is the dir the golden's `<run>` names.
fn try_same(golden: &Value, got: &Value, at: &str, run_dir: &str) -> Result<(), String> {
    if let Some(text) = golden.as_str() {
        if text == TIME {
            return got.as_f64().map(|_| ()).ok_or_else(|| {
                format!("{at}: the figure is a number, the golden owes {TIME}, the Rust answered {got}")
            });
        }
        if let Some(rest) = text.strip_prefix(&format!("{RUN}/")) {
            let want = format!("{run_dir}/{rest}");
            return match got.as_str() {
                Some(have) if have == want => Ok(()),
                other => Err(format!(
                    "{at}: the path is {other:?} where the golden owes {want:?} (<run> is the run dir)"
                )),
            };
        }
        if text == RUN {
            return got
                .as_str()
                .filter(|path| !path.is_empty())
                .map(|_| ())
                .ok_or_else(|| format!("{at}: the path is a string, the golden owes {RUN}, the Rust answered {got}"));
        }
    }
    match (golden, got) {
        (Value::Object(want), Value::Object(have)) => {
            let want_keys: Vec<&str> = want.keys().map(String::as_str).collect();
            let have_keys: Vec<&str> = have.keys().map(String::as_str).collect();
            if want_keys != have_keys {
                return Err(format!(
                    "{at}: the keys are {have_keys:?} where the golden owes {want_keys:?}"
                ));
            }
            for (key, value) in want {
                let found = have.get(key).ok_or_else(|| format!("{at}: the key {key} is missing"))?;
                try_same(value, found, &format!("{at}.{key}"), run_dir)?;
            }
            Ok(())
        }
        (Value::Array(want), Value::Array(have)) => {
            if want.len() != have.len() {
                return Err(format!(
                    "{at}: {} items where the golden owes {}",
                    have.len(),
                    want.len()
                ));
            }
            for (index, (value, found)) in want.iter().zip(have).enumerate() {
                try_same(value, found, &format!("{at}[{index}]"), run_dir)?;
            }
            Ok(())
        }
        _ if golden == got => Ok(()),
        _ => Err(format!("{at}: the Rust answered {got} where the golden owes {golden}")),
    }
}

/// Which session a request step ran on: the golden records the totals file's
/// name for session A and `null` for the session without one.
fn session_of(step: &Value) -> &'static str {
    if step.get("totals_file").is_some_and(Value::is_string) {
        "A"
    } else {
        "B"
    }
}

/// The state the golden's steps are replayed over: one router handle (its shown
/// model is the session's), one registry per session, the app rebuilt when the
/// golden's key or the session has changed. The key is a start-up setting of
/// ONE server: the golden sets it on session A's server alone (`tools/
/// pricing_fixtures.py` 391-392), so each session carries its own.
struct Replay {
    handle: RouterHandle,
    model: ModelId,
    dir: PathBuf,
    /// The key each session's server was set to (empty: no key).
    keys: [String; 2],
    /// The session of the step before this one: the `api-key` step sets the key
    /// of the session it was recorded on.
    current: Option<&'static str>,
    /// The app on its port, and the session and key it was built for.
    served: Option<(u16, &'static str, String)>,
    session_a: Option<TotalsRegistry>,
    session_b: Option<TotalsRegistry>,
    /// The pricing cases replayed and matched.
    seen: usize,
    /// The session's one reset step, replayed for the state it leaves.
    resets: usize,
    /// The request steps out of this round's scope, skipped and counted.
    skipped: usize,
    findings: Vec<String>,
}

impl Replay {
    /// The key one session's server carries.
    fn key_of(&self, session: &str) -> &str {
        if session == "A" {
            &self.keys[0]
        } else {
            &self.keys[1]
        }
    }

    /// The session's registry, built on its first step.
    fn registry(&mut self, session: &str) -> TotalsRegistry {
        let slot = if session == "A" {
            &mut self.session_a
        } else {
            &mut self.session_b
        };
        if slot.is_none() {
            let given: Option<String> = if session == "A" {
                let path = self.dir.join("pricing-totals.json");
                Some(
                    path.to_str()
                        .unwrap_or_else(|| panic!("the scratch dir is text"))
                        .to_owned(),
                )
            } else {
                None
            };
            *slot = Some(session_registry(given.as_deref(), CliPrices::default(), stamp()));
        }
        slot.clone()
            .unwrap_or_else(|| panic!("the session's registry is built"))
    }

    /// The app for one step: rebuilt when the session's key or the session has
    /// moved since the last request, as `live_routes_tm10b2b.rs` rebuilds
    /// around its key (the key is a start-up setting; the registry outlives the
    /// app, so the pricing state carries across the rebuild).
    async fn app_for(&mut self, session: &'static str) -> u16 {
        let key = self.key_of(session).to_owned();
        let rebuild = match &self.served {
            Some((_, served_session, served_key)) => *served_session != session || *served_key != key,
            None => true,
        };
        if rebuild {
            let registry = self.registry(session);
            let port = serve_session(&self.handle, self.model, &key, registry).await;
            self.served = Some((port, session, key));
        }
        self.served.as_ref().map_or(0, |(port, _, _)| *port)
    }

    /// One golden request, compared with the golden's answer and, where the
    /// golden records it, the totals file's content. `Err` carries the finding,
    /// so one run names every case that differs instead of stopping at the
    /// first.
    async fn request(&mut self, step: &Value) -> Result<(), String> {
        let session = session_of(step);
        self.current = Some(session);
        let method = step["method"].as_str().unwrap_or_default().to_owned();
        let path = step["path"].as_str().unwrap_or_default().to_owned();
        let case = step["case"].as_str().unwrap_or("?").to_owned();
        let port = self.app_for(session).await;
        let headers = headers_of(step, port);
        let pairs: Vec<(&str, &str)> = headers
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_str()))
            .collect();
        let body = body_of(step);
        let answer = send(port, &method, &path, &pairs, &body).await;
        let want = u16::try_from(step["status"].as_u64().unwrap_or_default())
            .unwrap_or_else(|_| panic!("the golden's status fits a u16"));
        if answer.status != want {
            return Err(format!(
                "{case} {method} {path}: the status is {} where the golden owes {want}",
                answer.status
            ));
        }
        let text = String::from_utf8_lossy(&answer.body).into_owned();
        let got: Value = serde_json::from_str(&text).unwrap_or_else(|err| panic!("{method} {path}: {text}: {err}"));
        if case == "P1-refuse-nan" {
            // The recorded difference (the module's docs): the 400 and the
            // error shape are the reference's, the sentence is serde_json's,
            // pinned as `tests/totals_tm4_route.rs` pins it.
            if got["error"]["type"].as_str() != Some("invalid_request_error") {
                return Err(format!(
                    "{case}: the error type is {} where the golden owes invalid_request_error",
                    got["error"]["type"]
                ));
            }
            if got["error"]["message"].as_str() != Some(SERDE_NAN) {
                return Err(format!(
                    "{case}: the sentence is {:?} where serde_json owes {SERDE_NAN:?} (the golden owes the Python's {:?})",
                    got["error"]["message"], step["req_body"]
                ));
            }
        } else {
            try_same(
                &step["body"],
                &got,
                &format!("{case} {method} {path}"),
                self.dir.to_str().unwrap_or_default(),
            )
            .map_err(|err| format!("{case} {err}"))?;
        }
        // The totals file's content after the call, where the golden records
        // one (session B runs without a file and records `null`).
        if let Some(after) = step.get("totals_file_after").filter(|value| !value.is_null()) {
            let name = step["totals_file"]
                .as_str()
                .unwrap_or_else(|| panic!("the step records the file it checked"));
            let raw = fs::read(self.dir.join(name)).unwrap_or_else(|err| panic!("the totals file {name} reads: {err}"));
            let file: Value =
                serde_json::from_slice(&raw).unwrap_or_else(|err| panic!("the totals file {name} is JSON: {err}"));
            try_same(
                after,
                &file,
                &format!("{case} the totals file"),
                self.dir.to_str().unwrap_or_default(),
            )
            .map_err(|err| format!("{case} {err}"))?;
        }
        Ok(())
    }
}

/// The replay: every step of the golden, in order, over one handle and one
/// registry per session.
#[tokio::test(flavor = "multi_thread")]
async fn the_pricing_goldens_replay() {
    let doc = goldens();
    let steps = doc["steps"]
        .as_array()
        .unwrap_or_else(|| panic!("the goldens carry steps"));
    let pricing_cases = steps
        .iter()
        .filter(|step| step["kind"].as_str() == Some("request") && step["path"].as_str() == Some("/api/pricing"))
        .count();
    assert!(
        pricing_cases >= MIN_PRICING_CASES,
        "the goldens carry {pricing_cases} /api/pricing cases, the replay owes at least {MIN_PRICING_CASES}"
    );

    let dir = scratch();
    // The registry reads the totals file once at start-up (the reference's
    // `load_totals`, `serve/server.py` 781-801): the golden's seed step is
    // written BEFORE the registry spawns - the replay's seed step rewrites
    // the same contents.
    let seed = steps
        .iter()
        .find(|step| step["kind"].as_str() == Some("totals-seed"))
        .unwrap_or_else(|| panic!("the goldens carry a totals-seed step"));
    seed_file(&dir, seed);
    // The registry of session A exists before the router: the core's accounting
    // seam is installed at the spawn, and the seam is the registry the
    // session's routes take their reset tickets from (the
    // `tests/totals_reset_tm10b2a.rs` rig's wiring: `Hooks { accounting }`,
    // then `attach_router`).
    let given = dir
        .join("pricing-totals.json")
        .to_str()
        .unwrap_or_else(|| panic!("the scratch dir is text"))
        .to_owned();
    let registry_a = session_registry(Some(&given), CliPrices::default(), stamp());
    let (handle, model) = router_over(&registry_a);

    let mut replay = Replay {
        handle,
        model,
        dir,
        keys: [String::new(), String::new()],
        current: None,
        served: None,
        session_a: Some(registry_a),
        session_b: None,
        seen: 0,
        resets: 0,
        skipped: 0,
        findings: Vec::new(),
    };
    for step in steps {
        match step["kind"].as_str().unwrap_or_default() {
            "totals-seed" => {
                seed_file(&replay.dir, step);
            }
            "api-key" => {
                // The key is a start-up setting of ONE server: the golden sets
                // it on the session it was recorded on (session A's server,
                // `tools/pricing_fixtures.py` 391-392), so it lands on the
                // session of the step before - and no other session's app is
                // rebuilt around it.
                let session = replay
                    .current
                    .unwrap_or_else(|| panic!("the golden sets the key after a request step"));
                let slot = if session == "A" {
                    &mut replay.keys[0]
                } else {
                    &mut replay.keys[1]
                };
                *slot = step["key"].as_str().unwrap_or_default().to_owned();
            }
            "request" => {
                let path = step["path"].as_str().unwrap_or_default();
                if path == "/api/pricing" {
                    match replay.request(step).await {
                        Ok(()) => replay.seen += 1,
                        Err(finding) => replay.findings.push(finding),
                    }
                } else if step["case"].as_str() == Some("G1-same-reset") {
                    // The session's one totals reset: not a pricing case, but
                    // the later pricing cases' `totals_file_after` records the
                    // state it leaves (requests 0, the prices kept), so the
                    // replay runs it and checks its answer too.
                    match replay.request(step).await {
                        Ok(()) => replay.resets += 1,
                        Err(finding) => replay.findings.push(finding),
                    }
                } else {
                    replay.skipped += 1;
                }
            }
            // `Router.shown` over the stub router: TM10b-2a's subject, not
            // this round's.
            "router-shown" => {}
            other => panic!("the goldens carry a step of kind {other:?}"),
        }
    }
    assert_eq!(
        replay.seen + replay.findings.len(),
        pricing_cases,
        "every golden /api/pricing case was replayed"
    );
    assert_eq!(replay.resets, 1, "the session's one reset step was replayed");
    assert!(
        replay.findings.is_empty(),
        "the Rust does not answer the goldens ({} of {pricing_cases} cases differ):\n{}",
        replay.findings.len(),
        replay.findings.join("\n")
    );
}

/// Rule R5.1 with the start-up registry: `shown()` runs first - while the
/// registration runs and no model is registered, the route answers the start-up
/// 503 with `Retry-After` (`serve/handler.py` 142-148's `starting_guard` over
/// `Router.shown`'s `ServerStarting`, `serve/router.py` 681-685). The rig's one
/// slot never registers, so the gate is the only thing standing between the
/// request and a router with no shown model - and the plant that drops the gate
/// from the handler turns THIS test red: the request would reach the telemetry
/// view, find no shown model and answer the `owner_gone` 503 instead.
///
/// F1's order, over the same keyed rig: the `starting_guard` only CATCHES the
/// `ServerStarting` that `router.shown()` raises (706 for this route), and
/// `shown()` runs AFTER `_authorized` (619), the own-page check (626-627, over
/// `_own_page` 1016-1031) and the control body (654-660) - so during start-up
/// (a) a keyless request answers the 401, not the 503; (b) a foreign-Origin
/// request answers 403 and a text/plain one 415; and only (c) a valid, keyed,
/// same-host JSON POST answers the start-up 503 with `Retry-After`. The plant
/// that puts `starting_gate` back FIRST (the old order) turns (a) red; the
/// plant that drops the gate entirely turns (c) red.
#[tokio::test(flavor = "multi_thread")]
async fn the_starting_gate_answers_the_startup_503() {
    let mut setup = Setup::new(Config::default());
    let slots_registry = setup.startup([SlotEntry::new(MODEL, "basalt.basalt", 4096)]);
    let model = slots_registry.slots().first().map_or(ModelId(0), |slot| slot.model);
    let handle = setup.spawn_with_registry(slots_registry, BTreeMap::new(), None, Hooks::logging());
    handle
        .hw(snapshot())
        .unwrap_or_else(|err| panic!("the reading reaches the actor: {err}"));
    let cfg = ServerConfig {
        models: vec![(model, MODEL.to_string())],
        api_key: STARTUP_KEY.to_string(),
        control_wait: CONTROL_WAIT,
        ..ServerConfig::default()
    };
    let state = PricingRoutes::new(handle.clone(), cfg.clone(), TotalsRegistry::default());
    let router = app(handle, cfg).merge(pricing_router(state).method_not_allowed_fallback(method_not_found));
    let port = serve(router).await;

    // (a) The key gate first: a keyless request on a keyed server answers the
    // 401 (`_authorized`, handler 619 over 453-462), never the start-up 503.
    let answer = send(
        port,
        "POST",
        "/api/pricing",
        &[("Content-Type", "application/json")],
        b"{}",
    )
    .await;
    assert_eq!(
        answer.status,
        401,
        "the key gate answers before the start-up gate (handler 619): {}",
        String::from_utf8_lossy(&answer.body)
    );

    // (b) The own-page check is before the start-up gate too: a foreign Origin
    // answers the 403 (handler 626-627 over `_own_page` 1028-1030), a
    // text/plain body the 415 (`_own_page` 1018-1020).
    let bearer = format!("Bearer {STARTUP_KEY}");
    let answer = send(
        port,
        "POST",
        "/api/pricing",
        &[
            ("Authorization", bearer.as_str()),
            ("Content-Type", "application/json"),
            ("Origin", "http://evil.example"),
        ],
        b"{}",
    )
    .await;
    assert_eq!(
        answer.status,
        403,
        "the own-page check answers before the start-up gate (handler 626-627): {}",
        String::from_utf8_lossy(&answer.body)
    );
    let answer = send(
        port,
        "POST",
        "/api/pricing",
        &[("Authorization", bearer.as_str()), ("Content-Type", "text/plain")],
        b"{}",
    )
    .await;
    assert_eq!(
        answer.status,
        415,
        "the content-type check answers before the start-up gate (`_own_page` 1018-1020): {}",
        String::from_utf8_lossy(&answer.body)
    );

    // (c) A valid, keyed, same-host JSON POST passes every gate that precedes
    // the start-up gate and answers IT: the 503 with `Retry-After`.
    let same_origin = format!("http://127.0.0.1:{port}");
    let answer = send(
        port,
        "POST",
        "/api/pricing",
        &[
            ("Authorization", bearer.as_str()),
            ("Content-Type", "application/json"),
            ("Origin", same_origin.as_str()),
        ],
        b"{}",
    )
    .await;
    assert_eq!(
        answer.status,
        503,
        "the start-up 503 stands: {}",
        String::from_utf8_lossy(&answer.body)
    );
    let body: Value = serde_json::from_slice(&answer.body).unwrap_or_else(|err| panic!("the answer is JSON: {err}"));
    assert_eq!(
        body,
        json!({"error": {
            "type": "server_error",
            "message": "the server is starting: 0 of 1 models checked; try again shortly"
        }}),
        "the start-up body with its text (rule 12c, `Router.starting_text`)"
    );
    assert_eq!(
        answer.headers.get("retry-after").and_then(|value| value.to_str().ok()),
        Some("5"),
        "the start-up 503 carries the `Retry-After` (rule R4.10, `RETRY_AFTER_S`)"
    );
}

/// A scratch dir of THIS test under `logs/tmp/` (the task rule: no `/tmp`),
/// carrying THIS process's id AND this test's own name: nextest runs one
/// binary's tests at once, and the two replays of this file would otherwise
/// `remove_dir_all` each other's totals files out from under their owners.
fn scratch_reset() -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/tm10b2b2b2-reset");
    prune_dead(&root);
    let dir = root.join(format!("in-process-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap_or_else(|err| panic!("the scratch dir creates: {err}"));
    dir
}

/// A scratch dir of the shown-model test under `logs/tmp/` (the task rule: no
/// `/tmp`), carrying THIS process's id AND this test's own name - the
/// `scratch_reset()` rule's: nextest runs one binary's tests at once, and a
/// fixed dir would have each `remove_dir_all` the others' totals files out from
/// under their owners.
fn scratch_shown() -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/tm10b2b2b2-shown");
    prune_dead(&root);
    let dir = root.join(format!("in-process-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap_or_else(|err| panic!("the scratch dir creates: {err}"));
    dir
}

/// One session's rig of the B2 reset replay: the golden's session is ONE
/// server (`tools/pricing_fixtures.py` builds one `Server` per session), so
/// each session carries its own router handle - whose core processes the
/// session's reset tickets through the session's registry, the
/// `tests/totals_reset_tm10b2a.rs` rig's wiring (`Hooks { accounting }` at the
/// spawn, `attach_router` after) - its own registry over the session's totals
/// file, and the app over both on a fresh loopback port.
struct ResetRig {
    handle: RouterHandle,
    model: ModelId,
    registry: TotalsRegistry,
    dir: PathBuf,
    /// The key the session's server carries: the golden's `api-key` step sets
    /// it and the app is rebuilt around it, as [`Replay::app_for`] treats it.
    key: String,
    /// The app on its port, and the key it was built for.
    served: Option<(u16, String)>,
}

impl ResetRig {
    /// The rig over one session's totals file. The file is seeded by the
    /// golden's `totals-seed` step BEFORE this runs - the registry reads the
    /// file once at start-up, as the reference's `load_totals` did
    /// (`serve/server.py` 781-801) - and `None` is the session without one.
    fn new(dir: PathBuf, given: Option<&str>) -> Self {
        fs::create_dir_all(&dir).unwrap_or_else(|err| panic!("the session dir creates: {err}"));
        let registry = session_registry(given, CliPrices::default(), stamp());
        let (handle, model) = router_over(&registry);
        Self {
            handle,
            model,
            registry,
            dir,
            key: String::new(),
            served: None,
        }
    }

    /// The app on its port, rebuilt when the session's key changed since the
    /// last request (the key is a start-up setting; the registry outlives the
    /// app, so the books carry across the rebuild).
    async fn app_for(&mut self) -> u16 {
        let rebuild = match &self.served {
            Some((_, served_key)) => *served_key != self.key,
            None => true,
        };
        if rebuild {
            let port = serve_session(&self.handle, self.model, &self.key, self.registry.clone()).await;
            self.served = Some((port, self.key.clone()));
        }
        self.served.as_ref().map_or(0, |(port, _)| *port)
    }

    /// One golden step's request over the real socket. `Err` carries the
    /// finding, so one run names every case that differs instead of stopping
    /// at the first.
    async fn send_step(&mut self, step: &Value) -> Result<(u16, HeaderMap, Vec<u8>), String> {
        let case = step["case"].as_str().unwrap_or("?").to_owned();
        let method = step["method"].as_str().unwrap_or_default().to_owned();
        let path = step["path"].as_str().unwrap_or_default().to_owned();
        let port = self.app_for().await;
        let headers = headers_of(step, port);
        let pairs: Vec<(&str, &str)> = headers
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_str()))
            .collect();
        let body = body_of(step);
        let answer = send(port, &method, &path, &pairs, &body).await;
        let want = u16::try_from(step["status"].as_u64().unwrap_or_default())
            .unwrap_or_else(|_| panic!("the golden's status fits a u16"));
        if answer.status != want {
            return Err(format!(
                "{case} {method} {path}: the status is {} where the golden owes {want}",
                answer.status
            ));
        }
        Ok((answer.status, answer.headers, answer.body))
    }

    /// One session-A pricing step, as STATE for the reset cases: the request
    /// over the real socket and the status against the golden - the later
    /// reset cases' `totals_file_after` records the prices and counters these
    /// steps leave. The body and the file are `the_pricing_goldens_replay`'s;
    /// a status mismatch is a finding here, so the replay never builds state
    /// on a wrong answer.
    async fn state_request(&mut self, step: &Value) -> Result<(), String> {
        self.send_step(step).await.map(|_| ())
    }

    /// One golden `/api/totals-reset` step, answered as the golden owes: the
    /// status and the body, the totals file's content where the golden records
    /// one, and the `.prev.json` move where the golden records it - its parsed
    /// content where the step carries `previous_file` (`null`: none stands),
    /// and the moved file standing on disk where the answer names it.
    async fn request(&mut self, step: &Value) -> Result<(), String> {
        let case = step["case"].as_str().unwrap_or("?").to_owned();
        let (_, _, body) = self.send_step(step).await?;
        let text = String::from_utf8_lossy(&body).into_owned();
        let got: Value = serde_json::from_str(&text)
            .unwrap_or_else(|err| panic!("{}: {text}: {err}", step["path"].as_str().unwrap_or_default()));
        let run_dir = self.dir.to_str().unwrap_or_default();
        try_same(&step["body"], &got, &case, run_dir).map_err(|err| format!("{case} {err}"))?;
        // The totals file's content after the call, where the golden records
        // one (the session without a file records `null`).
        if let Some(after) = step.get("totals_file_after").filter(|value| !value.is_null()) {
            let name = step["totals_file"]
                .as_str()
                .unwrap_or_else(|| panic!("the step records the file it checked"));
            let raw = fs::read(self.dir.join(name)).unwrap_or_else(|err| panic!("the totals file {name} reads: {err}"));
            let file: Value =
                serde_json::from_slice(&raw).unwrap_or_else(|err| panic!("the totals file {name} is JSON: {err}"));
            try_same(after, &file, &format!("{case} the totals file"), run_dir)
                .map_err(|err| format!("{case} {err}"))?;
        }
        // The `.prev.json` the golden records: `previous_file` is its parsed
        // content after the call, or `null` when none stands - and `null` is
        // owed only with none on disk, which is checked for the session
        // WITHOUT a totals file (the 400 of R1-no-path moved nothing).
        let prev_name = step["totals_file"].as_str().map(|file| {
            let base = file.strip_suffix(".json").unwrap_or(file);
            format!("{base}.prev.json")
        });
        if let Some(want) = step.get("previous_file") {
            match (&prev_name, want) {
                (Some(prev), parsed) if !parsed.is_null() => {
                    let raw = fs::read(self.dir.join(prev))
                        .unwrap_or_else(|err| panic!("the previous file {prev} reads: {err}"));
                    let file: Value = serde_json::from_slice(&raw)
                        .unwrap_or_else(|err| panic!("the previous file {prev} is JSON: {err}"));
                    try_same(parsed, &file, &format!("{case} the previous file"), run_dir)
                        .map_err(|err| format!("{case} {err}"))?;
                }
                (Some(prev), _) => {
                    if self.dir.join(prev).exists() {
                        return Err(format!("{case}: the golden owes no previous file, {prev} stands"));
                    }
                }
                (None, _) => {
                    if !want.is_null() {
                        return Err(format!(
                            "{case}: the golden owes a previous file for a session without one"
                        ));
                    }
                    for entry in fs::read_dir(&self.dir).unwrap_or_else(|err| panic!("the scratch dir reads: {err}")) {
                        let entry = entry.unwrap_or_else(|err| panic!("the scratch dir entry reads: {err}"));
                        if entry.file_name().to_string_lossy().ends_with(".prev.json") {
                            return Err(format!(
                                "{case}: the golden owes no previous file, {} stands",
                                entry.path().display()
                            ));
                        }
                    }
                }
            }
        }
        // A 200 that names a `previous` path recorded the move: the moved
        // file stands on disk under the run dir. The golden's `<run>` IS this
        // rig's dir (`try_same` checked the answer names the same path).
        if let Some(previous) = step["body"]["previous"].as_str() {
            let relative = previous.strip_prefix(&format!("{RUN}/")).unwrap_or(previous);
            if !self.dir.join(relative).is_file() {
                return Err(format!(
                    "{case}: the answer names {previous} and the moved file does not stand"
                ));
            }
        }
        Ok(())
    }
}

/// The B2 replay's state: the golden's three sessions' rigs, built as the
/// steps reach them (A and C at their `totals-seed` steps, B at its first
/// request), and the counts of the walk.
struct ResetReplay {
    dir: PathBuf,
    rig_a: Option<ResetRig>,
    rig_c: Option<ResetRig>,
    rig_b: Option<ResetRig>,
    seen: usize,
    state_seen: usize,
    findings: Vec<String>,
    state_findings: Vec<String>,
}

impl ResetReplay {
    /// The golden's `totals-seed` step: the file is seeded BEFORE the session's
    /// registry spawns - the registry reads the file once at start-up, as the
    /// reference's `load_totals` did (`serve/server.py` 781-801).
    fn seed(&mut self, step: &Value) {
        let name = step["file"]
            .as_str()
            .unwrap_or_else(|| panic!("the seed step carries its file"));
        let sub = self.dir.join(name.strip_suffix(".json").unwrap_or(name));
        fs::create_dir_all(&sub).unwrap_or_else(|err| panic!("the session dir creates: {err}"));
        seed_file(&sub, step);
        let given = sub
            .join(name)
            .to_str()
            .unwrap_or_else(|| panic!("the scratch dir is text"))
            .to_owned();
        let rig = ResetRig::new(sub, Some(&given));
        if name == "pricing-totals.json" {
            self.rig_a = Some(rig);
        } else {
            self.rig_c = Some(rig);
        }
    }

    /// One golden request step: session A's pricing steps ride as STATE (their
    /// answers belong to `the_pricing_goldens_replay`), the
    /// `/api/totals-reset` steps are the cases, the rest are out of this
    /// file's B2 subject.
    async fn request(&mut self, step: &Value) {
        let path = step["path"].as_str().unwrap_or_default();
        let session = match step["totals_file"].as_str() {
            Some("pricing-totals.json") => "A",
            Some("reset-totals.json") => "C",
            _ => "B",
        };
        if path == "/api/pricing" && session == "A" {
            let rig = self.rig_a.as_mut().unwrap_or_else(|| panic!("session A's rig stands"));
            match rig.state_request(step).await {
                Ok(()) => self.state_seen += 1,
                Err(finding) => self.state_findings.push(finding),
            }
            return;
        }
        if path != "/api/totals-reset" {
            // The pricing cases of session B: this file's B2 subject is the
            // reset; `the_pricing_goldens_replay` owns them.
            return;
        }
        let rig = match session {
            "A" => self
                .rig_a
                .as_mut()
                .unwrap_or_else(|| panic!("session A's rig was seeded before its steps")),
            "C" => self
                .rig_c
                .as_mut()
                .unwrap_or_else(|| panic!("session C's rig was seeded before its steps")),
            _ => {
                let dir = self.dir.join("b");
                self.rig_b.get_or_insert_with(|| ResetRig::new(dir, None))
            }
        };
        if step["case"].as_str() == Some("R1-missing") {
            // The fixture drops the session's totals file before R1-missing
            // (`tools/pricing_fixtures.py` 406-407, `Server::drop_totals_file`):
            // the case's input IS the missing file, and the golden records it -
            // the answer's `previous` is `null`.
            let name = step["totals_file"]
                .as_str()
                .unwrap_or_else(|| panic!("R1-missing names the file it drops"));
            fs::remove_file(rig.dir.join(name))
                .unwrap_or_else(|err| panic!("the totals file is dropped for R1-missing: {err}"));
        }
        match rig.request(step).await {
            Ok(()) => self.seen += 1,
            Err(finding) => self.findings.push(finding),
        }
    }
}

/// The B2 replay: every `/api/totals-reset` case of the goldens, in order,
/// over the rig the golden's three servers were - one router handle whose
/// core processes the session's reset tickets through the session's registry,
/// one app per session on a real socket. The golden is ONE document over
/// THREE servers (`tools/pricing_fixtures.py`): session A over the seeded
/// `pricing-totals.json` (its pricing steps ride the replay as state, their
/// answers belonging to `the_pricing_goldens_replay`), session C over the
/// seeded `reset-totals.json` - the fixture DROPS that file before R1-missing,
/// which the replay reproduces (`tools/pricing_fixtures.py` 406-407) - and
/// session B without a totals file. Every case is covered by the real core:
/// the 200s ride a ticket the core answers through the accounting seam, the
/// 400 of R1-no-path is the registry's own at-once answer (no send), and the
/// gate cases never reach the reset at all.
#[tokio::test(flavor = "multi_thread")]
async fn the_totals_reset_goldens_replay() {
    let doc = goldens();
    let steps = doc["steps"]
        .as_array()
        .unwrap_or_else(|| panic!("the goldens carry steps"));
    let reset_cases = steps
        .iter()
        .filter(|step| step["kind"].as_str() == Some("request") && step["path"].as_str() == Some("/api/totals-reset"))
        .count();
    assert!(
        reset_cases >= MIN_RESET_CASES,
        "the goldens carry {reset_cases} /api/totals-reset cases, the replay owes at least {MIN_RESET_CASES}"
    );
    let state_steps = steps
        .iter()
        .filter(|step| {
            step["kind"].as_str() == Some("request")
                && step["path"].as_str() == Some("/api/pricing")
                && step["totals_file"].as_str() == Some("pricing-totals.json")
        })
        .count();

    let mut replay = ResetReplay {
        dir: scratch_reset(),
        rig_a: None,
        rig_c: None,
        rig_b: None,
        seen: 0,
        state_seen: 0,
        findings: Vec::new(),
        state_findings: Vec::new(),
    };
    for step in steps {
        match step["kind"].as_str().unwrap_or_default() {
            "totals-seed" => replay.seed(step),
            "api-key" => {
                // The key is a start-up setting of ONE server: the golden sets
                // it on session A (step 33), and the app is rebuilt around it.
                replay
                    .rig_a
                    .as_mut()
                    .unwrap_or_else(|| panic!("the golden sets the key after a request step"))
                    .key = step["key"].as_str().unwrap_or_default().to_owned();
            }
            "request" => replay.request(step).await,
            // `Router.shown` over the stub router: TM10b-2a's subject.
            "router-shown" => {}
            other => panic!("the goldens carry a step of kind {other:?}"),
        }
    }
    assert_eq!(
        replay.seen + replay.findings.len(),
        reset_cases,
        "every golden /api/totals-reset case was replayed"
    );
    assert_eq!(
        replay.state_seen + replay.state_findings.len(),
        state_steps,
        "every session-A pricing step rode the replay as state"
    );
    assert!(
        replay.findings.is_empty() && replay.state_findings.is_empty(),
        "the Rust does not answer the goldens ({} reset and {} state findings):\n{}\n{}",
        replay.findings.len(),
        replay.state_findings.len(),
        replay.findings.join("\n"),
        replay.state_findings.join("\n")
    );
}

/// B2's start-up gate: the same never-registered rig as
/// `the_starting_gate_answers_the_startup_503`, over `/api/totals-reset` -
/// the plant that drops the gate from the gated reset handler turns THIS test
/// red: the request would reach the telemetry view, find no shown model and
/// answer the `owner_gone` 503 instead of the start-up 503 with `Retry-After`.
///
/// F1's order over the same keyed rig, the reset route's half (the guard
/// catches `router.shown()` at 732, after `_authorized` 619, the own-page check
/// 626-627 and the control body 654-660): (a) keyless answers the 401, (b) a
/// foreign Origin 403 and a text/plain body 415, (c) only a valid, keyed,
/// same-host JSON POST answers the start-up 503 with `Retry-After`. The plant
/// that puts `starting_gate` back FIRST in the reset handler turns (a) red; the
/// plant that drops the gate turns (c) red.
#[tokio::test(flavor = "multi_thread")]
async fn the_totals_reset_starting_gate_answers_the_startup_503() {
    let mut setup = Setup::new(Config::default());
    let slots_registry = setup.startup([SlotEntry::new(MODEL, "basalt.basalt", 4096)]);
    let model = slots_registry.slots().first().map_or(ModelId(0), |slot| slot.model);
    let handle = setup.spawn_with_registry(slots_registry, BTreeMap::new(), None, Hooks::logging());
    handle
        .hw(snapshot())
        .unwrap_or_else(|err| panic!("the reading reaches the actor: {err}"));
    let cfg = ServerConfig {
        models: vec![(model, MODEL.to_string())],
        api_key: STARTUP_KEY.to_string(),
        control_wait: CONTROL_WAIT,
        ..ServerConfig::default()
    };
    let state = PricingRoutes::new(handle.clone(), cfg.clone(), TotalsRegistry::default());
    let router = app(handle, cfg).merge(pricing_router(state).method_not_allowed_fallback(method_not_found));
    let port = serve(router).await;

    // (a) The key gate first: a keyless request on a keyed server answers the
    // 401 (`_authorized`, handler 619 over 453-462), never the start-up 503.
    let answer = send(
        port,
        "POST",
        "/api/totals-reset",
        &[("Content-Type", "application/json")],
        b"{}",
    )
    .await;
    assert_eq!(
        answer.status,
        401,
        "the key gate answers before the start-up gate (handler 619): {}",
        String::from_utf8_lossy(&answer.body)
    );

    // (b) The own-page check is before the start-up gate too: a foreign Origin
    // answers the 403 (handler 626-627 over `_own_page` 1028-1030), a
    // text/plain body the 415 (`_own_page` 1018-1020).
    let bearer = format!("Bearer {STARTUP_KEY}");
    let answer = send(
        port,
        "POST",
        "/api/totals-reset",
        &[
            ("Authorization", bearer.as_str()),
            ("Content-Type", "application/json"),
            ("Origin", "http://evil.example"),
        ],
        b"{}",
    )
    .await;
    assert_eq!(
        answer.status,
        403,
        "the own-page check answers before the start-up gate (handler 626-627): {}",
        String::from_utf8_lossy(&answer.body)
    );
    let answer = send(
        port,
        "POST",
        "/api/totals-reset",
        &[("Authorization", bearer.as_str()), ("Content-Type", "text/plain")],
        b"{}",
    )
    .await;
    assert_eq!(
        answer.status,
        415,
        "the content-type check answers before the start-up gate (`_own_page` 1018-1020): {}",
        String::from_utf8_lossy(&answer.body)
    );

    // (c) A valid, keyed, same-host JSON POST passes every gate that precedes
    // the start-up gate and answers IT: the 503 with `Retry-After`.
    let same_origin = format!("http://127.0.0.1:{port}");
    let answer = send(
        port,
        "POST",
        "/api/totals-reset",
        &[
            ("Authorization", bearer.as_str()),
            ("Content-Type", "application/json"),
            ("Origin", same_origin.as_str()),
        ],
        b"{}",
    )
    .await;
    assert_eq!(
        answer.status,
        503,
        "the start-up 503 stands: {}",
        String::from_utf8_lossy(&answer.body)
    );
    let body: Value = serde_json::from_slice(&answer.body).unwrap_or_else(|err| panic!("the answer is JSON: {err}"));
    assert_eq!(
        body,
        json!({"error": {
            "type": "server_error",
            "message": "the server is starting: 0 of 1 models checked; try again shortly"
        }}),
        "the start-up body with its text (rule 12c, `Router.starting_text`)"
    );
    assert_eq!(
        answer.headers.get("retry-after").and_then(|value| value.to_str().ok()),
        Some("5"),
        "the start-up 503 carries the `Retry-After` (rule R4.10, `RETRY_AFTER_S`)"
    );
}

/// The shown-model test's two totals files, seeded in `dir`: ALPHA's and BETA's,
/// each with a distinct `since` so the two are tellable apart before any
/// operation. The registry reads each once at start-up (`serve/server.py`
/// 781-801), so the seed stands before it spawns. Returns the base path text,
/// the two files' paths and ALPHA's seed bytes (the "untouched" comparison).
fn seed_two_model_totals(dir: &Path) -> (String, PathBuf, PathBuf, Vec<u8>) {
    let base = dir.join("shown-totals");
    let base_text = base
        .to_str()
        .unwrap_or_else(|| panic!("the base path is text"))
        .to_owned();
    let alpha_file = dir.join("shown-totals.alpha.json");
    let beta_file = dir.join("shown-totals.beta.json");
    let alpha_seed = json!({
        "since": 1_111_i64,
        "requests": 1,
        "prompt": 2,
        "reused": 0,
        "written": 0,
        "prompt_ms": 0.0,
        "decode_ms": 0.0
    });
    let beta_seed = json!({
        "since": 2_222_i64,
        "requests": 3,
        "prompt": 4,
        "reused": 0,
        "written": 0,
        "prompt_ms": 0.0,
        "decode_ms": 0.0
    });
    let alpha_text = serde_json::to_string(&alpha_seed).unwrap_or_else(|err| panic!("the seed is written: {err}"));
    let beta_text = serde_json::to_string(&beta_seed).unwrap_or_else(|err| panic!("the seed is written: {err}"));
    fs::write(&alpha_file, alpha_text.as_bytes()).unwrap_or_else(|err| panic!("ALPHA's seed file writes: {err}"));
    fs::write(&beta_file, beta_text.as_bytes()).unwrap_or_else(|err| panic!("BETA's seed file writes: {err}"));
    let alpha_bytes = alpha_text.into_bytes();
    (base_text, alpha_file, beta_file, alpha_bytes)
}

/// The shown-model test's router: BETA's slot registers FIRST, so BETA is the
/// front - the model the router SHOWS (`serve/router.py` 706-708, `add_service`'
/// `_front`) - and ALPHA's second. This is the server's own registration path
/// (`registry::on_registered`, the actor-side half of `add_service`): the front
/// is the first registration and `current` is never set, so `shown` falls back
/// to the front. The synchronous Telemetry-view round trip at the end drains the
/// registration commands (the actor's biased select takes `reg_rx` before
/// `cmd_rx`) before the first request can race them. Returns the handle and the
/// two models' ids, ALPHA first.
async fn shown_model_router(registry: &TotalsRegistry) -> (RouterHandle, ModelId, ModelId) {
    let mut setup = Setup::new(Config::default());
    let slots_registry = setup.startup([
        SlotEntry::new(BETA, "basalt.basalt", 4096),
        SlotEntry::new(ALPHA, "basalt.basalt", 4096),
    ]);
    assert_eq!(
        slots_registry.slots().len(),
        2,
        "the start-up registry carries the two configured slots"
    );
    let beta_id = slots_registry.slots().first().map_or(ModelId(0), |slot| slot.model);
    let alpha_id = slots_registry.slots().get(1).map_or(ModelId(1), |slot| slot.model);
    let handle = setup.spawn_with_registry(
        slots_registry,
        BTreeMap::new(),
        None,
        Hooks {
            accounting: Arc::new(registry.clone()),
            ..Hooks::logging()
        },
    );
    registry.attach_router(handle.clone());
    handle
        .hw(snapshot())
        .unwrap_or_else(|err| panic!("the reading reaches the actor: {err}"));
    handle
        .registry()
        .ready(0, Checked::served(BETA))
        .unwrap_or_else(|err| panic!("BETA's slot comes up: {err}"));
    handle
        .registry()
        .ready(1, Checked::served(ALPHA))
        .unwrap_or_else(|err| panic!("ALPHA's slot comes up: {err}"));
    handle
        .registry()
        .finish()
        .unwrap_or_else(|err| panic!("the registration finishes: {err}"));
    handle
        .views(Views::Telemetry)
        .unwrap_or_else(|err| panic!("the actor takes the view read: {err}"))
        .await
        .unwrap_or_else(|err| panic!("the view read is answered: {err}"));
    (handle, alpha_id, beta_id)
}

/// F3: the routes act on the SHOWN model - the name the core reports through
/// `TelemetryView.shown` (`serve/router.py` 748-754's `Router.shown`, read here
/// through the router's telemetry view, never re-derived) - not on the first
/// CONFIGURED model. BETA is registered first (the front - the shown model);
/// ALPHA is configured first (`cfg.models[0]`). POST `/api/pricing` writes
/// BETA's totals file and leaves ALPHA's byte-identical; POST
/// `/api/totals-reset` moves BETA's file to `.prev.json` and leaves ALPHA's
/// alone (no `.prev.json`, byte-identical). The plant that replaces the shown
/// name with the first configured model's name (`cfg.models[0].1`) turns THIS
/// test red: the routes would act on ALPHA's files.
#[tokio::test(flavor = "multi_thread")]
async fn the_routes_act_on_the_shown_model_not_the_first_configured() {
    let dir = scratch_shown();
    let (base_text, alpha_file, beta_file, alpha_seed) = seed_two_model_totals(&dir);
    let models = vec![ALPHA.to_string(), BETA.to_string()];
    let start = TotalsRegistry::spawn(&TotalsSetup {
        given: Some(&base_text),
        config: None,
        models: &models,
        multi: true,
        reset: false,
        prices: CliPrices::default(),
        now: stamp(),
    });
    assert!(
        start.refusals.is_empty(),
        "the two models are accepted: {:?}",
        start.refusals
    );
    let registry = start.registry;
    let (handle, alpha_id, beta_id) = shown_model_router(&registry).await;
    let cfg = ServerConfig {
        models: vec![(alpha_id, ALPHA.to_string()), (beta_id, BETA.to_string())],
        control_wait: CONTROL_WAIT,
        ..ServerConfig::default()
    };
    let state = PricingRoutes::new(handle.clone(), cfg.clone(), registry);
    let router = app(handle, cfg).merge(pricing_router(state).method_not_allowed_fallback(method_not_found));
    let port = serve(router).await;

    // POST /api/pricing acts on the SHOWN model (BETA): BETA's file carries the
    // new price; ALPHA's - the first CONFIGURED model - is byte-identical.
    let answer = send(
        port,
        "POST",
        "/api/pricing",
        &[("Content-Type", "application/json")],
        br#"{"cost_input_per_million": 7.5}"#,
    )
    .await;
    assert_eq!(
        answer.status,
        200,
        "the pricing POST on the shown model: {}",
        String::from_utf8_lossy(&answer.body)
    );
    let beta_after: Value =
        serde_json::from_slice(&fs::read(&beta_file).unwrap_or_else(|err| panic!("BETA's file reads: {err}")))
            .unwrap_or_else(|err| panic!("BETA's file is JSON: {err}"));
    assert_eq!(
        beta_after["cost_input_per_million"].as_f64(),
        Some(7.5),
        "the price landed on the SHOWN model's file"
    );
    assert_eq!(
        fs::read(&alpha_file).unwrap_or_else(|err| panic!("ALPHA's file reads: {err}")),
        alpha_seed,
        "the first CONFIGURED model's file is untouched by the pricing"
    );

    // POST /api/totals-reset acts on the SHOWN model (BETA): BETA's file moves
    // to `.prev.json` carrying its pre-reset state, the fresh file zeroes the
    // counters and keeps the price; ALPHA's stays alone (no `.prev.json`,
    // byte-identical).
    let answer = send(
        port,
        "POST",
        "/api/totals-reset",
        &[("Content-Type", "application/json")],
        b"{}",
    )
    .await;
    assert_eq!(
        answer.status,
        200,
        "the totals reset on the shown model: {}",
        String::from_utf8_lossy(&answer.body)
    );
    let beta_prev = dir.join("shown-totals.beta.prev.json");
    assert!(beta_prev.is_file(), "the SHOWN model's file moved to .prev.json");
    assert!(
        !dir.join("shown-totals.alpha.prev.json").exists(),
        "the first CONFIGURED model's file did not move"
    );
    let beta_prev_value: Value =
        serde_json::from_slice(&fs::read(&beta_prev).unwrap_or_else(|err| panic!("BETA's .prev.json reads: {err}")))
            .unwrap_or_else(|err| panic!("BETA's .prev.json is JSON: {err}"));
    assert_eq!(
        beta_prev_value["cost_input_per_million"].as_f64(),
        Some(7.5),
        "the .prev.json carries the SHOWN model's pre-reset state"
    );
    let beta_reset: Value =
        serde_json::from_slice(&fs::read(&beta_file).unwrap_or_else(|err| panic!("BETA's file reads: {err}")))
            .unwrap_or_else(|err| panic!("BETA's file is JSON: {err}"));
    assert_eq!(
        beta_reset["requests"].as_u64(),
        Some(0),
        "the SHOWN model's counters are zeroed by the reset"
    );
    assert_eq!(
        beta_reset["cost_input_per_million"].as_f64(),
        Some(7.5),
        "the reset keeps the price it was given"
    );
    assert_eq!(
        fs::read(&alpha_file).unwrap_or_else(|err| panic!("ALPHA's file reads: {err}")),
        alpha_seed,
        "ALPHA's file is still untouched after the reset"
    );
}
