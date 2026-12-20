//! The two request faults of the REAL generic child - a tool whose
//! `parameters_json` does not parse (`openai_child/stream.rs` 674) and a named
//! `tool_choice` the request does not offer (`openai_child/stream.rs` 765) -
//! answered as the 400 refusals they are, on the three priming routes.
//!
//! `tests/turn_ld0b_primed.rs`'s
//! `a_request_fault_as_the_first_event_is_refused_with_a_400_before_the_headers`
//! scripts the `Failed` itself; this file drives it through the child's own
//! stream code: every generation runs [`flowtilla_engine::openai_child::stream::forward`]
//! against the scripted fake upstream - the very function
//! `OpenAiChildBackend::generate_engine` runs on its task, death map at the
//! identity it is while the child lives. Either site reverting to
//! `status: None` therefore turns this test red: the status-less
//! `invalid_request_error` is not a `ValueError` to
//! [`flowtilla_server`'s classification](flowtilla_engine::outcome) - it is
//! held, and the answer opens as a 200 stream.
//!
//! The request the child builds is fixed by the wrapper, not read off the
//! HTTP ask, because neither fault is reachable from the served API: every
//! surface re-serializes a tool schema through `Value::to_string` (always
//! valid JSON), and a named choice missing from the offered tools is refused
//! by `tool_choice_of`'s `forced_call` mirror (`serve/frontend.py` 999-1014)
//! before any engine call. The two faults stand behind those guards, as
//! refusals of a `GenRequest` an in-process builder got wrong - and the
//! `ChildFaults` wrapper hands `forward` exactly such requests.
//!
//! The class of the answer, item by item: `forward` reports a
//! body-building failure through the stream's terminal report
//! (`forward_with_death`, before it connects), so the fault reaches the
//! driver as the engine's **first event**, not as a `generate` return - the
//! same read `primed` waits for, which is why the primed wait refuses it
//! before the headers (`serve/prompt.py` 154-157, `serve/handler.py`
//! 863-867). The fake upstream records every request it sees: the control
//! ask reaches it, and a fault that never connected never does.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::future::Future;
use std::io::{Read as _, Write as _};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use axum::body::to_bytes;
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderMap, HeaderName};
use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::generate::{
    channel, ChatMessage, ContentPart, GenRequest, GenStream, Lease as EngineLease, Prompt, Role, ToolChoice, ToolSpec,
};
use flowtilla_engine::openai_child::stream::forward;
use flowtilla_engine::outcome::EngineResult;
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

/// The model every case names: the one a single-model server serves.
const MODEL: &str = "basalt";

/// The schema that does not parse, as `child_chat_body`'s `tool_json` words
/// its refusal (`openai_child/stream.rs` 674).
const BROKEN_SCHEMA_MESSAGE: &str =
    "tool \"broken\" has a parameters_json that is not valid JSON: key must be a string at line 1 column 2";

/// The tool named but not offered, as `child_chat_body` words it
/// (`openai_child/stream.rs` 765).
const NAMED_TOOL_MESSAGE: &str = "the request chooses the tool \"nope\", which it does not offer";

/// The `OpenAI` two-key error body of a refusal, as `err_body`
/// (`flowtilla_api::errors`) renders it for the chat and Messages routes.
fn q(text: &str) -> String {
    Value::String(text.to_string()).to_string()
}

fn openai_error(kind: &str, message: &str) -> String {
    format!("{{\"error\": {{\"type\": {}, \"message\": {}}}}}", q(kind), q(message))
}

/// The Responses four-key body with the `null` a cell leaves for `param` and
/// `code`.
fn responses_error_nulls(message: &str, kind: &str, param: Option<&str>, code: Option<&str>) -> String {
    let param = param.map_or_else(|| "null".to_string(), q);
    let code = code.map_or_else(|| "null".to_string(), q);
    format!(
        "{{\"error\": {{\"message\": {}, \"type\": {}, \"param\": {}, \"code\": {}}}}}",
        q(message),
        q(kind),
        param,
        code
    )
}

/// One answer as it went on the wire: the status, the `content-type` and the
/// whole body, raw.
struct Wire {
    status: u16,
    content_type: String,
    body: String,
}

/// Drive one request and record what came back, headers and body both.
async fn drive(server: &TestServer, path: &str, body: Value) -> Wire {
    let request = server.build_post(path, body.to_string().into_bytes(), &[]);
    let response = server.response(request).await;
    let status = response.status().as_u16();
    let headers = response.headers().clone();
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    Wire {
        status,
        content_type: header_of(&headers, &CONTENT_TYPE),
        body: String::from_utf8_lossy(&bytes).into_owned(),
    }
}

fn header_of(headers: &HeaderMap, name: &HeaderName) -> String {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("<none>")
        .to_string()
}

/// One priming route: its path and the streamed ask that primes it.
type RouteCase = (&'static str, fn() -> Value);

/// The three priming routes with their streamed asks. A fault never reaches
/// the parsed ask, so the plain question stands for all three.
const THREE_ROUTES: [RouteCase; 3] = [
    ("/v1/chat/completions", chat_ask),
    ("/v1/messages", messages_ask),
    ("/v1/responses", responses_ask),
];

fn chat_ask() -> Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": "Hi"}], "stream": true})
}

fn responses_ask() -> Value {
    json!({"model": MODEL, "input": "Hi", "stream": true})
}

fn messages_ask() -> Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": "Hi"}], "stream": true})
}

/// The child under test: [`forward`] aimed at the scripted upstream - the
/// generic child's stream code, request building included - on a lifecycle
/// that rides the fake engine. A `Some` override is the `GenRequest` every
/// generation builds and forwards, whatever the route asked for: the fault
/// the case names. A `None` forwards what the route built - the control path
/// that must reach the fake.
struct ChildFaults {
    inner: Arc<FakeBackend>,
    upstream: SocketAddr,
    request_override: Option<GenRequest>,
}

impl ChildFaults {
    fn new(upstream: SocketAddr, request_override: Option<GenRequest>) -> Arc<Self> {
        Arc::new(Self {
            inner: FakeBackend::builder(MODEL).build().into(),
            upstream,
            request_override,
        })
    }
}

impl Backend for ChildFaults {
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
        request: GenRequest,
    ) -> impl Future<Output = EngineResult<GenStream>> + Send {
        let addr = self.upstream;
        let request = self.request_override.clone().unwrap_or(request);
        async move {
            let (stream, producer) = channel();
            tokio::spawn(async move {
                forward(
                    addr,
                    MODEL,
                    &request,
                    producer,
                    Duration::from_secs(30),
                    Duration::from_secs(30),
                )
                .await;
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

/// The scripted upstream: answers the child's one POST path with an ok SSE
/// answer ending on `[DONE]`, and counts the requests it saw. A fault refuses
/// the request before the child connects, so the count standing still during
/// a fault case is part of what the case pins.
struct Upstream {
    port: u16,
    seen: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Upstream {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("the upstream binds");
        let port = listener.local_addr().expect("the upstream has an address").port();
        listener.set_nonblocking(true).expect("the accept loop polls");
        let seen = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let thread = {
            let seen = Arc::clone(&seen);
            let stop = Arc::clone(&stop);
            std::thread::spawn(move || {
                while !stop.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            stream.set_nonblocking(false).expect("a request is read to its end");
                            let mut head = Vec::new();
                            let mut byte = [0u8; 1];
                            while !head.ends_with(b"\r\n\r\n") {
                                if stream.read(&mut byte).unwrap_or(0) == 0 {
                                    break;
                                }
                                head.push(byte[0]);
                            }
                            if head.ends_with(b"\r\n\r\n") {
                                seen.fetch_add(1, Ordering::SeqCst);
                                let answer =
                                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\ndata: [DONE]\n\n";
                                let _ = stream.write_all(answer.as_bytes());
                                let _ = stream.flush();
                            }
                            let _ = stream.shutdown(Shutdown::Both);
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        Err(e) => panic!("the upstream accepts: {e}"),
                    }
                }
            })
        };
        Self {
            port,
            seen,
            stop,
            thread: Some(thread),
        }
    }

    /// The requests the upstream has answered since it started.
    fn requests(&self) -> usize {
        self.seen.load(Ordering::SeqCst)
    }
}

impl Drop for Upstream {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        // Wake the poll: a connect the loop answers with nothing and drops.
        if let Ok(stream) = TcpStream::connect(("127.0.0.1", self.port)) {
            let _ = stream.shutdown(Shutdown::Both);
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The plain chat prompt both faults are built onto.
fn prompt_request() -> GenRequest {
    GenRequest::new(
        Prompt::Messages(vec![ChatMessage::new(
            Role::User,
            vec![ContentPart::Text("hi".to_string())],
        )]),
        16,
    )
}

/// A `GenRequest` whose one tool schema is the text that does not parse.
fn broken_schema_request() -> GenRequest {
    let mut request = prompt_request();
    request.tools = vec![ToolSpec::new("broken".to_string(), "{oops".to_string())];
    request
}

/// A `GenRequest` that names a tool it never offers.
fn named_tool_request() -> GenRequest {
    let mut request = prompt_request();
    request.tool_choice = ToolChoice::Named("nope".to_string());
    request
}

/// The resident single-model server whose engine is the real child's stream
/// code over the scripted fake.
async fn child_server(upstream: SocketAddr, request_override: Option<GenRequest>) -> TestServer {
    let server = TestServer::start_with(&[MODEL], vec![ChildFaults::new(upstream, request_override)], |_| {})
        .await
        .expect("the server starts");
    server.raise().await.expect("the engines start");
    server
}

/// The two faults, raised by the real `child_chat_body` while it builds the
/// request - before any byte goes to the (live, answering) upstream - reach
/// the driver as the engine's first event, are Python's `request_err`
/// `ValueError` (`serve/engine/process.py` 200-209, `serve/handler.py`
/// 863-867) and are refused before the headers: a 400 with the route's own
/// body and the request's own words, and no SSE byte anywhere. The control
/// ask first: without a fault the same rig streams off the fake, so the 400
/// is the fault's doing and not the harness's.
#[tokio::test]
async fn a_request_fault_raised_by_the_real_child_is_refused_with_a_400_before_the_headers() {
    let upstream = Upstream::start();
    let addr = SocketAddr::from(([127, 0, 0, 1], upstream.port));

    // The control: the route's own request, no fault, reaches the fake and
    // streams.
    let control = child_server(addr, None).await;
    let wire = drive(&control, "/v1/chat/completions", chat_ask()).await;
    assert_eq!(wire.status, 200, "the faultless ask streams: {}", wire.body);
    assert_eq!(wire.content_type, "text/event-stream", "it is the same stream");
    assert_eq!(upstream.requests(), 1, "and the fake saw exactly that one request");
    drop(control);

    for (fault, request, message) in [
        (
            "the schema that does not parse",
            broken_schema_request(),
            BROKEN_SCHEMA_MESSAGE,
        ),
        (
            "the tool named but not offered",
            named_tool_request(),
            NAMED_TOOL_MESSAGE,
        ),
    ] {
        let server = child_server(addr, Some(request)).await;
        for (path, ask) in THREE_ROUTES {
            let wire = drive(&server, path, ask()).await;
            assert_eq!(
                wire.status, 400,
                "{path}: {fault} is refused at its own 400: {}",
                wire.body
            );
            assert_eq!(
                wire.content_type, "application/json",
                "{path}: {fault}: a refusal before the headers is a body and not a stream"
            );
            assert!(
                !wire.body.starts_with("data: "),
                "{path}: {fault}: no SSE frame went out before it: {}",
                wire.body
            );
            let want = if path == "/v1/responses" {
                responses_error_nulls(message, "invalid_request_error", Some("input"), None)
            } else {
                openai_error("invalid_request_error", message)
            };
            assert_eq!(
                wire.body, want,
                "{path}: {fault}: the route's own refusal body, the request's words"
            );
            assert_eq!(
                upstream.requests(),
                1,
                "{path}: {fault}: the child refused the request before it connected to the upstream"
            );
        }
    }
}
