//! Mutation-test hardening for `flowtilla-server` (task mut-m4): one focused
//! test per surviving mutant group, each naming its mutant(s) as
//! `<file>:<line>:<col>`. Requests ride the same in-process `oneshot` drives
//! the other server test files use.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::Request;
use axum::http::{header, Method};
use axum::Router;
use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::fake_api::Gate;
use flowtilla_engine::generate::{channel, FinishReason, GenRequest, GenStream, Lease as EngineLease, Timings, Usage};
use flowtilla_engine::outcome::{EngineError, EngineResult};
use flowtilla_hw::hardware::{CardReading, Snapshot};
use flowtilla_router::api::{
    Checked, Config, Hooks, ModelId, RegistryCtl, ReplicaBackend, RouterHandle, Setup, SlotEntry, StartupView,
};
use flowtilla_server::routes::{app, ServerConfig};
use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::{json, Value};
use tokio::sync::watch;
use tower::ServiceExt;

// ---------------------------------------------------------------- fallback ----

/// `routes/mod.rs:245:21: replace == with != in fallback`. Only the GET half
/// kills the mutant. Under `!=` the GET on `/v1/completions` is taken by the
/// flipped POST arm - `req.method() != Method::POST` is true for a GET - and is
/// answered as an unmounted POST instead of the 405, so the GET assertions fail.
/// The POST half does NOT kill it: under `!=` a POST skips the flipped arm and
/// still falls through to the final bare 404, so `POST /not-a-route` - a path no
/// Python list knows and not under `/v1/`, answering the 404 Python gives an
/// unknown POST (unlike `/api/extra/tokencount`, which Python serves) - only pins
/// that bare 404. Both halves keep the current answer when `==` stands.
#[tokio::test]
async fn a_get_on_an_unmounted_post_only_path_answers_405_and_a_post_404() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    let (status, body, headers) = server.get_headers("/v1/completions").await;
    assert_eq!(status, 405, "GET /v1/completions: {body}");
    assert_eq!(
        headers.get("allow").and_then(|v| v.to_str().ok()),
        Some("POST"),
        "the 405 names the method: {headers:?}"
    );
    assert_eq!(
        body["error"]["message"], "/v1/completions answers a POST, not a GET",
        "{body}"
    );
    let (status, body) = server.post_json("/not-a-route", b"{}".to_vec(), &[]).await;
    assert_eq!(status, 404, "POST /not-a-route: {body}");
    assert_eq!(body, json!({"error": {"message": "not found"}}), "{body}");
}

// ---------------------------------------------------- the control body caps ----

/// `routes/body.rs:80:24: replace > with == in bounded_body_bytes`,
/// `routes/body.rs:80:24: replace > with >= in bounded_body_bytes` and
/// `routes/body.rs:262:15: replace > with >= in announced_within_cap`, all AT
/// the exact boundary: a JSON control body of exactly `CONTROL_BODY_MAX`
/// (65536) bytes passes the announced header check and the read check and
/// reaches the route's own answer; every mutant answers the 413 instead.
#[tokio::test]
async fn a_control_body_of_exactly_the_cap_is_read_not_refused() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    let mut body = br#"{"a":1}"#.to_vec();
    body.resize(65536, b' ');
    assert_eq!(body.len(), 65536);
    let (status, body) = server.post_json("/sleep", body, &[]).await;
    assert_eq!(status, 400, "a 65536-byte body is at the cap, not over it: {body}");
    assert_eq!(
        body["error"]["message"], "send an empty JSON object",
        "the body was read and parsed: {body}"
    );
}

/// `routes/body.rs:259:15: replace < with <= in announced_within_cap`. A
/// `Content-Length: 0` is Python's `0`, which passes: an announced length is
/// invalid when it is not a number or a negative one, and never when it is
/// zero. The answer a zero announces is the ROUTE's, not a body refusal: the
/// empty body is the empty JSON object `/sleep` asks for (`json_control_body`
/// hands an empty read back as no fields at all), so the route runs its control
/// on the shown model and answers the 200 `{"status": "asleep"}` - which the
/// mutant replaces with its own 400 "invalid Content-Length". Both figures are
/// pinned, so the row says WHICH answer a zero gets and not merely "not the 400".
#[tokio::test]
async fn an_announced_zero_content_length_is_not_invalid() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    let (status, body) = server.post_json("/sleep", Vec::new(), &[("content-length", "0")]).await;
    assert_eq!(status, 200, "a zero is not an invalid length: {status} {body}");
    assert_eq!(
        body,
        json!({"status": "asleep"}),
        "the zero was read as Python's 0 and the route answered its own body: {status} {body}"
    );
}

// ------------------------------------------------------------ starting_health ----

/// How long a health row waits for the start-up view to move to the state it
/// asks of: the actor publishes it on the pass that takes the registration
/// report, so this is a scheduling bound and not a figure the rule turns on.
const VIEW_WAIT: Duration = Duration::from_secs(10);

/// The start-up-registry server of the two `/health` rows, with the two seams
/// those rows need from the router: the report seam ([`RegistryCtl`], what
/// [`TestServer::registry`] hands out) and the published view the routes read
/// ([`RouterHandle::startup`]) - the watch `/health` answers off, so the row
/// waits on its change instead of polling the route on the wall clock.
/// `TestServer` keeps its handle to itself, so the rig is built the way
/// `tests/refusals.rs` builds one: the `Setup` builder, the registry's reserved
/// ids as the configured models, the app over the handle, and the machine
/// reading the test server sends before its first request.
struct StartupApp {
    /// The app `/health` is driven through.
    app: Router,
    /// The registration's report seam: which slot stood up, which failed, when
    /// the start is over (rule 12c).
    ctl: RegistryCtl,
    /// The actor's last published start-up state: the value `/health` reads.
    view: watch::Receiver<StartupView>,
    /// The handle the actor lives as long as (`handles.rs`'s `AliveGuard`).
    _handle: RouterHandle,
}

impl StartupApp {
    /// The server that listens before any model exists, `slots` being the
    /// configured `(alias, model file)` pairs - `TestServer::start_startup`'s
    /// rig, with the handle's seams in hand.
    fn start(slots: &[(&str, &str)]) -> Self {
        let mut setup = Setup::new(Config::default());
        let registry = setup.startup(slots.iter().map(|(alias, file)| SlotEntry::new(*alias, *file, 4096)));
        let models: Vec<(ModelId, String)> = registry
            .slots()
            .iter()
            .map(|slot| (slot.model, slot.name.clone()))
            .collect();
        let handle = setup.spawn_with_registry(registry, BTreeMap::new(), None, Hooks::logging());
        handle.hw(machine_snapshot(2)).expect("the reading reaches the actor");
        let ctl = handle.registry();
        let view = handle
            .startup()
            .expect("a router with the start-up wiring publishes its view");
        let cfg = ServerConfig {
            models,
            card_count: 2,
            control_wait: Duration::from_millis(250),
            ..ServerConfig::default()
        };
        let app = app(handle.clone(), cfg);
        Self {
            app,
            ctl,
            view,
            _handle: handle,
        }
    }

    /// One `GET /health` through the app in-process.
    async fn health(&self) -> (u16, Value) {
        let req = Request::builder()
            .method(Method::GET)
            .uri("http://127.0.0.1/health")
            .header(header::HOST, "127.0.0.1")
            .body(Body::empty())
            .expect("the request builds");
        let response = self.app.clone().oneshot(req).await.expect("the app answers");
        let status = response.status().as_u16();
        let bytes = axum::body::to_bytes(response.into_body(), 8 << 20)
            .await
            .expect("the body reads");
        let text = String::from_utf8_lossy(&bytes).to_string();
        (
            status,
            serde_json::from_str::<Value>(&text).unwrap_or_else(|_| Value::String(text)),
        )
    }

    /// The published view moved to a state `asked` answers to, or the row says
    /// so at [`VIEW_WAIT`]: the value is checked before each wait, so a view
    /// that moved between the report and here is never waited past.
    async fn wait_view(&mut self, asked: impl Fn(&StartupView) -> bool, what: &str) {
        loop {
            if asked(&self.view.borrow_and_update()) {
                return;
            }
            let moved = tokio::time::timeout(VIEW_WAIT, self.view.changed())
                .await
                .unwrap_or_else(|_elapsed| panic!("the start-up view never moved to {what} within {VIEW_WAIT:?}"));
            if let Err(went) = moved {
                panic!("the start-up view's owner went before {what}: {went}");
            }
        }
    }
}

/// A `card_count`-card machine reading, the figure `TestServer` hands its own
/// actor before the first request.
fn machine_snapshot(card_count: u32) -> Snapshot {
    Snapshot {
        taken_at: Instant::now(),
        cards: (0..card_count)
            .map(|card| CardReading {
                nvml_index: card,
                cuda_index: Some(card),
                total_mib: Some(24_576),
                free_mib: Some(20_000),
                processes: Some(Vec::new()),
            })
            .collect(),
        available_ram_mib: Some(65_536),
    }
}

/// `routes/status.rs:52:29: replace && with || in starting_health`. While
/// the registration runs but the first slot already stands up, a model IS
/// shown: `/health` answers the 200, not the start-up 503. `||` answers the
/// 503 (`registering || shown.is_none()` covers the registering half alone).
#[tokio::test]
async fn a_shown_model_while_the_registration_runs_answers_health_200() {
    const SLOTS: [(&str, &str); 2] = [("Alpha", "a.basalt"), ("Beta", "b.basalt")];
    let mut server = StartupApp::start(&SLOTS);
    server
        .ctl
        .ready(0, Checked::served("Alpha"))
        .expect("the report stands");
    // The published view is what the route reads, so the view is what the row
    // waits on: the pass that takes the report publishes it, and no sleep or
    // repeated request is needed to see the first slot shown.
    server
        .wait_view(|view| view.shown().is_some(), "the first slot shown")
        .await;
    let shown = server.view.borrow_and_update();
    assert!(
        shown.registering(),
        "the second slot still checks: {}",
        shown.starting_text()
    );
    drop(shown);
    let (status, body) = server.health().await;
    assert_eq!(status, 200, "Alpha is shown while Beta still checks: {body}");
    assert_eq!(body["status"], "ok", "{body}");
    assert_eq!(body["model"], "Alpha", "{body}");
}

/// `routes/status.rs:52:29: replace && with || in starting_health`, the
/// other half: the registration is over and nothing stood up - no model is
/// shown, but nothing is registering either, so `/health` stands and answers
/// the 200 with a null model. `||` reads the shown half alone and answers
/// the start-up 503 forever.
#[tokio::test]
async fn a_finished_registration_with_nothing_shown_answers_health_200() {
    const SLOTS: [(&str, &str); 2] = [("Alpha", "a.basalt"), ("Beta", "b.basalt")];
    let mut server = StartupApp::start(&SLOTS);
    let ctl = &server.ctl;
    ctl.failed(0, "no card").expect("the report stands");
    ctl.failed(1, "no card").expect("the report stands");
    ctl.finish().expect("the report stands");
    server
        .wait_view(|view| !view.registering(), "the registration ended")
        .await;
    let done = server.view.borrow_and_update();
    assert!(done.shown().is_none(), "nothing stood up: {}", done.starting_text());
    drop(done);
    let (status, body) = server.health().await;
    assert_eq!(status, 200, "the registration is over, shown or not: {body}");
    assert_eq!(body["status"], "ok", "{body}");
    assert!(body["model"].is_null(), "{body}");
}

// ------------------------------------------------------ the streamed refusal ----

/// The words of a `generate` that ran out its bound, as the fake engine's own
/// gate timeout names it (`flowtilla_engine::fake`, `op: "generate"` and the
/// gate's 10 s default) - the failure the two rows below arm.
const GATE_TIMEOUT: EngineError = EngineError::TimedOut {
    op: "generate",
    after_s: 10,
};

/// A `FakeBackend` whose generation holds on a gate, and says about the prompt
/// count whatever the row asks: `counted` makes it `Counted` and then the
/// tokens, and only then the gate's failure; not counted makes the failure the
/// generation's **first** event.
///
/// The driver primes a streamed answer on a text prompt: it reads the engine's
/// first event before the headers go out (`routes::turn`'s `Format::primed`), and
/// re-raises only a Python `ValueError` from that read
/// (`routes::turn`'s `raised_as_value_error`, `serve/prompt.py` 154-160) - so an
/// engine error that is not one arrives as this generation's first event and is
/// held to the stream, while the count in front of it ends the wait and sends the
/// headers on its own. The fake cannot say this itself: its count is spoken only
/// after its `generate` gate opens, which is why the row that wants the count
/// first needs an engine of its own. The lifecycle rides the fake behind it (the
/// books, the start, `generating`) and only `generate` is its own.
struct GatedReply {
    inner: Arc<FakeBackend>,
    gate: Arc<Gate>,
    /// Whether the generation counts its prompt before it holds.
    counted: bool,
}

impl GatedReply {
    fn new(model: &str, gate: Arc<Gate>, counted: bool) -> Arc<Self> {
        Arc::new(Self {
            inner: FakeBackend::builder(model).build().into(),
            gate,
            counted,
        })
    }

    /// The requests inside the engine (`SwapEngine.generating`), which a held
    /// reply is one of: the fake counts a request before it waits its gate.
    fn generating(&self) -> usize {
        self.inner.generating()
    }
}

impl Backend for GatedReply {
    fn start(
        &self,
        spec: &LaunchSpec,
        generation: EngineGeneration,
        on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        self.inner.start(spec, generation, on_spawn)
    }

    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.unload()
    }

    fn park(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.inner.park(fits)
    }

    fn wake(&self, free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.wake(free_mib)
    }

    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.evict()
    }

    fn sleep(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.inner.sleep(fits)
    }

    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.wake_from_sleep()
    }

    fn vram(&self, reserve_mib: Option<u64>) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.vram(reserve_mib)
    }

    fn exited(&self) -> impl Future<Output = Exit> + Send {
        self.inner.exited()
    }

    fn generate(
        &self,
        _lease: EngineLease,
        _request: GenRequest,
    ) -> impl Future<Output = EngineResult<GenStream>> + Send {
        let gate = Arc::clone(&self.gate);
        let counted = self.counted;
        let running = Arc::clone(&self.inner);
        async move {
            running.begin_generate();
            let (stream, producer) = channel();
            tokio::spawn(async move {
                if counted {
                    // The count the engine can tell, then the hold: the driver's
                    // `primed` wait ends here, the headers go out, and what the
                    // gate answers with rides the stream.
                    let _ = producer.counted(3);
                    if gate.wait().await.is_err() {
                        producer.error(GATE_TIMEOUT);
                    } else {
                        for token in ["a", "n", "s"] {
                            if producer.token(token).is_err() {
                                break;
                            }
                        }
                        producer.done(
                            FinishReason::Stop,
                            Usage {
                                prompt_tokens: 3,
                                completion_tokens: 3,
                                cached_tokens: 0,
                                reasoning_tokens: 0,
                            },
                            Timings::default(),
                        );
                    }
                } else {
                    // No count, so nothing stands between the request and the
                    // failure: the engine's first event is the failure itself,
                    // and there is no gate to hold it behind.
                    producer.error(GATE_TIMEOUT);
                }
                running.end_generate();
                producer.end();
            });
            Ok(stream)
        }
    }

    fn capabilities(&self) -> Capabilities {
        self.inner.capabilities()
    }

    fn death_note(&self) -> Option<String> {
        self.inner.death_note()
    }

    fn weights_bytes(&self) -> Option<u64> {
        self.inner.weights_bytes()
    }

    fn launch_fingerprint(&self) -> String {
        self.inner.launch_fingerprint()
    }
}

/// The chat stream's own error frame - the `data: ` line of the two-key error
/// object `AnswerWriter::failed` writes for an error that rides the stream
/// (`routes::turn`'s pump, `serve/handler.py` 1131-1136), with the event's
/// closing blank line. The sibling row below names the death of the engine's
/// `generate` bound, which `flowtilla-api`'s death arm words with `_died`'s
/// restart hint.
fn died_frame(message: &str) -> String {
    format!("data: {{\"error\": {{\"type\": \"server_error\", \"message\": \"{message}\"}}}}\n\n")
}

/// The streamed `/v1/chat/completions` of the row below, built the way
/// `tests/refusals.rs` builds its in-process requests - that row runs its own
/// app, so it drives it directly instead of through `TestServer`.
fn stream_request(model: &str) -> Request<Body> {
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": true,
    })
    .to_string();
    Request::builder()
        .method(Method::POST)
        .uri("http://127.0.0.1:8000/v1/chat/completions")
        .header(header::HOST, "127.0.0.1:8000")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body))
        .expect("the request builds")
}

/// `routes/chat.rs:65:34: replace << with >>` (making `CHAT_BODY_MAX` zero).
/// A stream whose grant wait runs out rides `await_reply`'s 503 through
/// `response_body`, which reads the refusal body under `CHAT_BODY_MAX`: with
/// the cap at zero the read fails and the answer goes out with an empty
/// body, no error JSON at all.
///
/// The ordering is made event-driven, not raced: `queue_beat` is set far above
/// `control_wait`, so a streamed answer's SSE headers can only be committed by
/// its GRANT (never by the beat), and the route commits them after the engine
/// took the generation (`grant_and_start` answers `Grant::Running` from
/// `start_generation`). So awaiting A's response head IS the wait for "A holds
/// the engine" - and `A`'s reply gate is what keeps it held, which makes B's
/// grant timeout a consequence of A's hold and not of scheduling: while A's turn
/// runs the swap B needs cannot start, so B's wait can only end at its bound.
///
/// A stands RESIDENT from the rig, not from a request: `control_wait` bounds
/// every grant (`body.rs:311` `await_reply`), and `/v1/load` awaits on that same
/// bound, so a cold A would put its engine LOAD inside the 1 s the row measures
/// B on and fail its own premise on a loaded box. `Setup::resident` - the seam
/// `TestServer::start` uses for "a model that stands loaded" - books A current
/// with no load ahead of its request, and its engine is started as
/// `TestServer::raise` starts it; `Setup::model` leaves B cold, so B still waits
/// on the swap A's held turn blocks. `TestServer` has no such shape (`start_with`
/// makes every model resident and B would be served at once), so the rig is
/// built here as `tests/refusals.rs` builds one; only B's wait is the 1 s bound.
#[tokio::test]
async fn a_stream_whose_grant_times_out_carries_the_refusal_body() {
    let gate = Gate::new();
    // A's engine counts its prompt and then holds on the gate. The count is what
    // lets A's stream commit its head: the driver primes a streamed answer on the
    // engine's first event (`routes::turn`'s `Format::primed`), so a reply that
    // says nothing through that wait - the plain gated fake - would have its head
    // held to the beat's bound instead of going out on the grant, which is what
    // this row's ordering is built on.
    let a = GatedReply::new("A", Arc::clone(&gate), true);
    let b = Arc::new(FakeBackend::builder("B").build());
    let mut setup = Setup::new(Config::default());
    // A: resident and current, its fake engine wired - a request on it is
    // granted with no load ahead of it. The booked pid is `TEST_PID_BASE + card`
    // as `testing.rs:31-33` demands for these rigs: never a real process.
    let (a_model, a_replica, a_generation) = setup.resident("A", 0, 10_000);
    // B: cold on its own card: its request needs the swap A's turn blocks.
    let (b_model, b_replica) = setup.model("B", 1, Vec::new());
    let handle = setup.spawn(
        BTreeMap::from([
            (a_replica, Arc::clone(&a) as Arc<dyn ReplicaBackend>),
            (b_replica, b as Arc<dyn ReplicaBackend>),
        ]),
        None,
        Hooks::logging(),
    );
    handle.hw(machine_snapshot(2)).expect("the reading reaches the actor");
    // The engine behind a resident booking is not started by the books: this is
    // `TestServer::raise`'s start - the generation is the one the books gave the
    // replica, so the lease the grant hands out is the one the engine runs under.
    let report: SpawnReport = Box::new(|_spawned| {});
    Arc::clone(&a)
        .start_op(
            LaunchSpec::new("A", "/packs/A.basalt"),
            EngineGeneration(a_generation.0),
            report,
        )
        .await
        .map_err(|err| err.to_string())
        .expect("A's engine stands up");
    let app = app(
        handle.clone(),
        ServerConfig {
            models: vec![(a_model, "A".to_string()), (b_model, "B".to_string())],
            card_count: 2,
            // The bound B's grant wait runs out at - the refusal this row reads.
            control_wait: Duration::from_secs(1),
            // And the queue's beat far above it, so the headers of a stream go
            // out on its grant or not at all: the head is the grant's own word.
            queue_beat: Duration::from_secs(30),
            ..ServerConfig::default()
        },
    );
    let held = app
        .clone()
        .oneshot(stream_request("A"))
        .await
        .expect("A's stream commits its head");
    assert_eq!(
        held.status().as_u16(),
        200,
        "A's stream committed its headers on its grant"
    );
    // No poll of the fake: the head went out after `generate_op` returned, and
    // the fake counts a request inside the engine before it waits its gate.
    assert_eq!(a.generating(), 1, "the held reply is inside the engine");
    // B queues behind the swap the held A turn blocks: its grant never arrives
    // while the gate holds, and the streamed wait runs out at its bound - the
    // 503 with its body, which the mutant answers bare. The read is bounded
    // well above the 1 s bound the wait itself carries.
    let refusal = app
        .clone()
        .oneshot(stream_request("B"))
        .await
        .expect("B's answer arrives");
    let status = refusal.status().as_u16();
    let bytes = tokio::time::timeout(
        Duration::from_secs(10),
        axum::body::to_bytes(refusal.into_body(), 8 << 20),
    )
    .await
    .expect("B's refusal body reads within its bound")
    .expect("the refusal body");
    let text = String::from_utf8_lossy(&bytes).to_string();
    let body = serde_json::from_str::<Value>(&text).unwrap_or(Value::String(text));
    assert_eq!(status, 503, "{body}");
    assert_eq!(
        body["error"]["message"], "the router did not answer within its bound",
        "the refusal body rides the stream: {body}"
    );
    // Let A go and take its answer: the held turn ends on the engine's word,
    // bounded here so a reply that never came is a failure and not a hang.
    gate.release();
    let drained = tokio::time::timeout(Duration::from_secs(10), axum::body::to_bytes(held.into_body(), 1 << 20))
        .await
        .expect("the released stream ends within its bound")
        .expect("the released stream reads");
    assert!(
        String::from_utf8_lossy(&drained).contains("[DONE]"),
        "the held request ended its own stream: {}",
        String::from_utf8_lossy(&drained)
    );
}

/// The same engine failure with **nothing before it**: the generation's first
/// event is the failure. Python's `primed` re-raises only a `ValueError` before
/// a stream's headers go out and holds every other exception to raise inside the
/// replay (`basalt @ 0db0a4faa, serve/prompt.py` 154-160), and an engine that ran
/// out its bound is `EngineSilent` - an `EngineDied` subclass, a `RuntimeError`
/// (`serve/engine/errors.py` 53 over 24), not a `ValueError`. So the headers go
/// out and the death rides the stream: 200, the opening chunk, the error frame
/// worded by `_died` with the restart hint (`serve/handler.py` 1131-1133) and the
/// `data: [DONE]` terminator - which is what `routes::turn`'s
/// `raised_as_value_error` gives the driver to do, and what the chat route's
/// refusing `Format::start_error` no longer does to it.
///
/// The row above is this same failure with the engine's count in front of it,
/// and the count is the only difference there either: it ends the wait, the
/// headers go out on it, and the failure rides the stream from there. The beat
/// stands at 30 s in both, so nothing but the engine's first event commits the
/// headers. The `ValueError` half of the same rule - the count's own refusal
/// answered before the headers on all three priming routes - is
/// `tests/turn_ld0b_primed.rs`.
#[tokio::test]
async fn an_engine_death_that_arrives_as_the_first_event_rides_the_stream() {
    let gate = Gate::new();
    let a = GatedReply::new("A", Arc::clone(&gate), false);
    let mut setup = Setup::new(Config::default());
    let (a_model, a_replica, a_generation) = setup.resident("A", 0, 10_000);
    let handle = setup.spawn(
        BTreeMap::from([(a_replica, Arc::clone(&a) as Arc<dyn ReplicaBackend>)]),
        None,
        Hooks::logging(),
    );
    handle.hw(machine_snapshot(1)).expect("the reading reaches the actor");
    let report: SpawnReport = Box::new(|_spawned| {});
    Arc::clone(&a)
        .start_op(
            LaunchSpec::new("A", "/packs/A.basalt"),
            EngineGeneration(a_generation.0),
            report,
        )
        .await
        .map_err(|err| err.to_string())
        .expect("A's engine stands up");
    let app = app(
        handle.clone(),
        ServerConfig {
            models: vec![(a_model, "A".to_string())],
            card_count: 1,
            control_wait: Duration::from_secs(1),
            // Far above the moment the failure arrives, so it is the driver's
            // wait that reads it and not a beat that had already committed.
            queue_beat: Duration::from_secs(30),
            ..ServerConfig::default()
        },
    );
    let answer = tokio::time::timeout(Duration::from_secs(10), app.oneshot(stream_request("A")))
        .await
        .expect("the stream arrives within its bound")
        .expect("the answer");
    let status = answer.status().as_u16();
    let content_type = answer
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("<none>")
        .to_string();
    let bytes = tokio::time::timeout(
        Duration::from_secs(10),
        axum::body::to_bytes(answer.into_body(), 8 << 20),
    )
    .await
    .expect("the streamed body reads within its bound")
    .expect("the streamed body");
    let text = String::from_utf8_lossy(&bytes).to_string();
    assert_eq!(status, 200, "the held death is the stream's, not a status: {text}");
    assert_eq!(content_type, "text/event-stream", "the headers went out: {text}");
    // The opening chunk first, then the death as the writer's own failure frame,
    // then the terminator: the shape of the same death mid-stream, which is what
    // Python's replay raises it into.
    let frame = died_frame(&format!("{GATE_TIMEOUT}; the next request restarts it"));
    let opening = text
        .find("chat.completion.chunk")
        .expect("the answer opened with its first chunk");
    let death = text
        .find(frame.as_str())
        .expect("the stream's error frame, worded by `_died`");
    assert!(opening < death, "the opening came before the death it carries: {text}");
    assert!(
        text.ends_with("data: [DONE]\n\n"),
        "the format's own terminator ends the stream: {text}"
    );
    gate.release();
}
