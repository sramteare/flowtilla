//! LD0b: the stream driver waits for the engine's prompt count before a
//! stream's headers go out.
//!
//! Python's `primed` (`basalt @ 0db0a4faa, serve/prompt.py` 136-162) advances
//! a streamed answer's events until the engine has counted a text prompt, so
//! an error the count finds - a prompt over the context - is answered *before*
//! the headers and not as a 200 carrying an error inside the stream. A
//! `ValueError` (any engine refusal or failure) is re-raised there; any other
//! exception (a dead engine) is held to raise inside the stream. Python calls
//! it on chat (`basalt @ 0db0a4faa, serve/handler.py` 1113), Responses (1172)
//! and Messages (1614); `_completions` has none, its stream opening first.
//!
//! `routes::turn`'s driver now does the same for a format whose `primed` is
//! true and a prompt that is not tokens, bounded by **the rest of the queue
//! beat** - the beat left once the time since the request's birth is subtracted,
//! which is the declared deviation and is documented on `wait_for_first_event`:
//! Python waits without a bound, Flowtilla waits at most the rest of the beat,
//! so the first bytes come no later than they do without the wait.
//!
//! This file is the wire proof of that: the count-time refusal as a real status
//! on the three priming routes, the same refusal riding a completions stream
//! that never waits, a count the engine does send moving no byte, the bound
//! committing the headers when the engine's first event is later than it - with
//! a late token and a late refusal - and the two edges of the bound itself: a
//! grant inside the beat that waits to the beat's end and no longer, and a grant
//! that lands after the beat committed, which waits for nothing.
//!
//! And the class of the event the wait reads, which is what `primed` decides by:
//! only a `ValueError` is re-raised before the headers, so the count's refusal is
//! the real status above while a death - `EngineDied`, a `RuntimeError` - is
//! held and rides the stream on the routes whose table holds it
//! (`a_death_held_by_the_wait_rides_the_messages_and_responses_streams`; chat's
//! half is `tests/mutants_m4.rs`), and a client that leaves inside the wait gets
//! its turn handed back
//! (`a_client_that_leaves_during_the_wait_hands_its_turn_back_once`).
//!
//! Every case is driven over HTTP through `TestServer` with a
//! `FakeBackend::builder(MODEL).count(...)` engine: `FakeCount::Refuse` is the
//! count-time refusal (`FlowtillaEngineError`-free, the fake's own
//! `overflow_error` words), `Sent(n)` the count an engine that can tell sends
//! and `Skip` the engine that cannot. The rig and the mask are
//! `tests/turn_ld0_snapshot.rs`'s copied, not edited (reqwest is banned here),
//! and `tests/messages_ld5.rs` is where the gate-driven "the first event is
//! late" shape comes from.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::to_bytes;
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderMap, HeaderName};
use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::{FakeBackend, FakeCount};
use flowtilla_engine::fake_api::{FakeLog, Gate};
use flowtilla_engine::generate::{
    channel, Delta, FinishReason, GenEvent, GenRequest, GenStream, Lease as EngineLease, Timings, Usage,
};
use flowtilla_engine::outcome::{EngineError, EngineResult};
use flowtilla_engine::shaping::CTX_SLACK;
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

/// The model every case names: the one a single-model server serves.
const MODEL: &str = "basalt";

/// The fake engine's context cap - its builder default, and the figure the
/// count-time refusal names.
const MAX_CONTEXT: u32 = 4096;

/// The queue beat the two bound cases run under: long enough that a resident
/// model's grant lands inside it on any box, short enough that the case does
/// not stand for a real beat.
const BEAT: Duration = Duration::from_millis(500);

/// When the two bound cases release their engine's gate: past [`BEAT`], so the
/// driver's wait has run out its bound and committed the headers before the
/// first event exists.
const RELEASE: Duration = Duration::from_millis(1200);

/// The beat of the two cases that **measure** the wait, and the moment their
/// engine (or its grant) lands: a second is long enough for the timing to be
/// read off the wall clock on a loaded box, and its handler bound - the beat
/// plus the driver's `COMMIT_SLACK` - is a second above it, so a wait bounded
/// by more than the beat is caught by the assertion and not by a timeout.
const TIMED_BEAT: Duration = Duration::from_millis(1000);
const LATE: Duration = Duration::from_millis(2500);

/// What a measured header may trail its bound by: scheduling, not a second
/// beat. Every case here is in-process, so this is timer resolution and the
/// runtime's own lag rather than a network.
const SLACK: Duration = Duration::from_millis(500);

/// The beat of the case whose client leaves **during** the wait: far longer
/// than the leave takes, so the wait is certainly still standing when the
/// client goes - and far longer than the seconds the case waits for the turn
/// back, which is what makes a wait that ignored the leave fail it instead of
/// passing 30 s late.
const BEAT_LONG: Duration = Duration::from_secs(30);
/// How long the holding engine (`FirstError::holding`) holds a request that
/// nobody cancels before it gives up on its own: far past the leave's fast
/// window below, so a driver that notices the leave cancels the engine long
/// before this, and a driver that does not still unwinds inside the case
/// instead of hanging it.
const HOLD_GIVEUP: Duration = Duration::from_secs(10);
/// How fast the driver's wait must hand a left request back: the wait watches
/// the client directly, so the leave lands in milliseconds - nowhere near the
/// engine's [`HOLD_GIVEUP`] or the wait's own bound.
const LEAVE_FAST: Duration = Duration::from_millis(1000);
/// The holding engine's poll step for the driver's cancel.
const HOLD_TICK: Duration = Duration::from_millis(10);

// The engine's words: the count-time refusal, exactly as the fake writes it.

/// The fake engine's count-time refusal: `overflow_error`
/// (`basalt @ 0db0a4faa, serve/prompt.py` 22-29) with the request's own prompt
/// length and cap, and `max(0, ctx - CTX_SLACK - n)` of room
/// (`crates/flowtilla-engine/src/fake.rs` 948-968, the one place these words
/// are written). A `Prompt::Messages` counts as nothing to the fake - it cannot
/// render one - and a `Prompt::Text` as one token per UTF-8 byte.
fn overflow(prompt_tokens: u32, max_new: u32, max_context: u32) -> String {
    let room = (i64::from(max_context) - CTX_SLACK - i64::from(prompt_tokens)).max(0);
    format!(
        "request exceeds the context window: prompt ({prompt_tokens} tokens) + max tokens ({max_new}) \
         exceeds the context ({max_context}); requests are never truncated. Send a smaller max_tokens \
         (at most {room} here), or start the server with --fit-max-tokens (or set \"fit-max-tokens\": true \
         in the \"engine\" section or a model entry of the --config file) to shorten it to the room left"
    )
}

/// A string as the JSON string these bodies carry: the escapes
/// `flowtilla_api`'s `py_string` writes, which for the ASCII a refusal holds is
/// serde's own.
fn q(text: &str) -> String {
    Value::String(text.to_string()).to_string()
}

/// The `OpenAI` two-key error body, byte for byte `err_body`
/// (`flowtilla_api::errors`): what the chat, completions and Messages routes
/// answer a refusal with.
fn openai_error(kind: &str, message: &str) -> String {
    format!("{{\"error\": {{\"type\": {}, \"message\": {}}}}}", q(kind), q(message))
}

/// The Responses four-key body (`flowtilla_api::responses::request::error_body`),
/// in the Python's key order: message, type, param, code.
fn responses_error(message: &str, kind: &str, param: &str, code: &str) -> String {
    format!(
        "{{\"error\": {{\"message\": {}, \"type\": {}, \"param\": {}, \"code\": {}}}}}",
        q(message),
        q(kind),
        q(param),
        q(code)
    )
}

// The mask: the two fields a second run cannot repeat
// (`tests/turn_ld0_snapshot.rs`, copied).

/// The offset of the earliest answer id in `rest`: a quoted `chatcmpl-` or
/// `cmpl-`, 24 lower-case hex digits and the closing quote. `"cmpl-` never
/// matches inside `"chatcmpl-` - the character before its `cmpl-` is a `t`, not
/// a quote - so the two searches cannot overlap.
fn id_at(rest: &str) -> Option<usize> {
    let chat = rest.find("\"chatcmpl-");
    let cmpl = rest.find("\"cmpl-");
    let open = match (chat, cmpl) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => return None,
    };
    let prefix = if rest[open..].starts_with("\"chatcmpl-") {
        "\"chatcmpl-".len()
    } else {
        "\"cmpl-".len()
    };
    let hex = rest.get(open + prefix..)?;
    let close = hex.find('"')?;
    let digits = hex.get(..close)?;
    (digits.len() == 24 && digits.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())).then_some(open)
}

/// Every answer id in `raw` as `"<masked:string>"`.
fn mask_ids(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(open) = id_at(rest) {
        out.push_str(&rest[..open]);
        out.push_str("\"<masked:string>\"");
        let tail = &rest[open + 1..];
        let close = tail.find('"').expect("the id value is quoted");
        rest = &tail[close + 1..];
    }
    out.push_str(rest);
    out
}

/// Every `"created": <number>` in `raw` as `"created": <masked:number>`.
fn mask_created(raw: &str) -> String {
    const KEY: &str = "\"created\": ";
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len());
    let mut i = 0;
    while i < bytes.len() {
        if raw[i..].starts_with(KEY) {
            let mut j = i + KEY.len();
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + KEY.len() {
                out.push_str("<masked:number>");
                i = j;
                continue;
            }
        }
        let ch = raw[i..].chars().next().expect("a char of the answer");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// The two fields that change between runs, masked; every other byte raw.
fn mask(raw: &str) -> String {
    mask_created(&mask_ids(raw))
}

// The rig.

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

/// A server whose one model is served by an engine that says `count` about its
/// prompt count, under the queue beat the case asks for and - where one is
/// handed - an engine whose first event waits on a gate.
async fn raised(count: FakeCount, beat: Option<Duration>, gate: Option<Arc<Gate>>) -> TestServer {
    let mut builder = FakeBackend::builder(MODEL).count(count);
    if let Some(gate) = gate {
        builder = builder.gate_generate(gate);
    }
    raised_with(Arc::new(builder.build()), beat).await
}

/// [`raised`]'s rig around an engine of the model's of the case's own: the same
/// resident single-model server under the queue beat it asks for.
async fn raised_with(backend: Arc<dyn ReplicaBackend>, beat: Option<Duration>) -> TestServer {
    let server = TestServer::start_with(&[MODEL], vec![backend], move |cfg| {
        if let Some(beat) = beat {
            cfg.queue_beat = beat;
        }
    })
    .await
    .expect("the server starts");
    server.raise().await.expect("the engines start");
    server
}

/// One streamed request per route: the plain question with `stream: true`. No
/// token cap, so every route asks the engine for `max_new` 0 and the refusal
/// names it.
fn chat_ask() -> Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": "Hi"}], "stream": true})
}

fn completions_ask() -> Value {
    json!({"model": MODEL, "prompt": "Hi", "stream": true})
}

fn responses_ask() -> Value {
    json!({"model": MODEL, "input": "Hi", "stream": true})
}

fn messages_ask() -> Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": "Hi"}], "stream": true})
}

/// The count-time refusal on the three routes that prime: a real 400 with the
/// route's own body, and no SSE byte anywhere. This is the `ValueError` half of
/// `primed`'s rule: the count's refusal is the plain `ValueError` of
/// `room_error`/`overflow_error` (`serve/prompt.py` 16-29), which `primed`
/// re-raises before the headers (`serve/prompt.py` 154-157, and
/// `routes::turn`'s `raised_as_value_error`), so the wait reads it and the route
/// answers it as a status - while the death of the case below, which is not a
/// `ValueError`, is held.
///
/// Chat answers it with the default `start_error` - the engine error as data at
/// the engine's own status and type, no retry ask (`routes::turn`'s
/// `Format::start_error`, which chat does not override) - through `err_body`.
/// Messages' Start cell is `error_map::messages_start`'s
/// `invalid_request_error` 400, rendered by `MessagesFormat::error_body_cause`
/// through the `BeforeHeaders` cell into the same two-key body. Responses' is
/// `error_map::responses_start`'s: 400, `invalid_request_error`, the `input`
/// param and - because the engine's own words name the context - the
/// `context_length_exceeded` code, in the four-key body.
#[tokio::test]
async fn the_count_refusal_is_answered_before_the_headers_on_the_three_priming_routes() {
    let server = raised(FakeCount::Refuse, None, None).await;
    // A `Prompt::Messages` counts as nothing to the fake, and no route here
    // asks for a token cap, so the refusal names 0 and 0 against the 4096 cap.
    let message = overflow(0, 0, MAX_CONTEXT);
    let cases: [(&str, Value, String); 3] = [
        (
            "/v1/chat/completions",
            chat_ask(),
            openai_error("invalid_request_error", &message),
        ),
        (
            "/v1/messages",
            messages_ask(),
            openai_error("invalid_request_error", &message),
        ),
        (
            "/v1/responses",
            responses_ask(),
            responses_error(&message, "invalid_request_error", "input", "context_length_exceeded"),
        ),
    ];
    for (path, ask, want) in cases {
        let wire = drive(&server, path, ask).await;
        assert_eq!(
            wire.status, 400,
            "{path}: the count's refusal is the answer, and not a 200 stream: {}",
            wire.body
        );
        assert_eq!(
            wire.content_type, "application/json",
            "{path}: a refusal before the headers is a body and not a stream"
        );
        assert!(
            !wire.body.starts_with("data: "),
            "{path}: no SSE frame went out before it: {}",
            wire.body
        );
        assert_eq!(wire.body, want, "{path}: the route's own body");
    }
}

/// The raw family does not wait: `_completions` (`serve/handler.py`) calls no
/// `primed`, so its stream opens first and the count-time refusal rides it -
/// the 200 SSE and the writer's failure frame, exactly as a mid-stream engine
/// error has always ridden it.
#[tokio::test]
async fn the_completions_route_does_not_wait_for_the_count() {
    let server = raised(FakeCount::Refuse, None, None).await;
    // The raw family's prompt is text, so the fake counts its UTF-8 bytes:
    // "Hi", no suffix, against the 4096 cap and no token ask.
    let message = overflow(2, 0, MAX_CONTEXT);
    let wire = drive(&server, "/v1/completions", completions_ask()).await;
    assert_eq!(
        wire.status, 200,
        "the raw family's stream opens before the count: {}",
        wire.body
    );
    assert_eq!(
        wire.content_type, "text/event-stream",
        "the stream is open, so the refusal has nowhere else to go"
    );
    assert_eq!(
        wire.body,
        format!(
            "data: {}\n\ndata: [DONE]\n\n",
            openai_error("invalid_request_error", &message)
        ),
        "the writer's failure frame and the family's terminator, and nothing else"
    );
}

/// A count the engine does send moves no byte: `FakeCount::Sent(7)` and
/// `FakeCount::Skip` are the same request to a client. The driver reads the
/// count before the headers and drops it - no frame is made of it - and the
/// pump reads on from the tokens behind it.
#[tokio::test]
async fn a_count_the_engine_sends_moves_no_byte_of_the_stream() {
    let counted = raised(FakeCount::Sent(7), None, None).await;
    let silent = raised(FakeCount::Skip, None, None).await;
    let ask = chat_ask();
    let with = drive(&counted, "/v1/chat/completions", ask.clone()).await;
    let without = drive(&silent, "/v1/chat/completions", ask).await;
    assert_eq!(with.status, 200, "the count does not change the status: {}", with.body);
    assert_eq!(
        mask(&with.body),
        mask(&without.body),
        "the count moves no byte of the stream:\nwith:   {}\nwithout: {}",
        with.body,
        without.body
    );
    assert!(
        with.body.contains("Thinking."),
        "the reply is whole behind the count: {}",
        with.body
    );
}

/// The bound: an engine whose first event is later than the queue beat still
/// gets its stream. The wait ran out its bound, so the headers went out on the
/// beat exactly as today's beat path puts them - and the reply arrives after.
///
/// The body's first frame is the answer's own opening and **not** the beat's
/// `: keep-alive` comment, which is what witnesses the grant landed inside the
/// beat and it was the driver's own bound that committed, not `grant_stream`'s.
#[tokio::test]
async fn the_bound_commits_the_headers_when_the_first_event_is_late() {
    let gate = Gate::new();
    let server = raised(FakeCount::Skip, Some(BEAT), Some(Arc::clone(&gate))).await;
    let opener = tokio::spawn(async move {
        tokio::time::sleep(RELEASE).await;
        gate.release();
    });
    let wire = drive(&server, "/v1/chat/completions", chat_ask()).await;
    opener.await.expect("the gate opens");
    assert_eq!(wire.status, 200, "the bound committed the headers: {}", wire.body);
    assert_eq!(wire.content_type, "text/event-stream", "it is a stream");
    assert!(
        !wire.body.starts_with(": keep-alive"),
        "the grant landed inside the beat, so this is the driver's own bound and not the beat path: {}",
        wire.body
    );
    assert!(
        wire.body.contains("answer of "),
        "the late reply still arrives: {}",
        wire.body
    );
    assert!(
        wire.body.ends_with("data: [DONE]\n\n"),
        "and the stream still ends: {}",
        wire.body
    );
}

/// The bound with a late refusal: the count-time error arrives after the wait
/// ran out, so there is no status code left to answer it with and it rides the
/// stream - the 200 and the writer's failure frame, as today's beat path has
/// always answered a refusal that lands after the headers.
#[tokio::test]
async fn the_bound_lets_a_late_count_refusal_ride_the_stream() {
    let gate = Gate::new();
    let server = raised(FakeCount::Refuse, Some(BEAT), Some(Arc::clone(&gate))).await;
    let opener = tokio::spawn(async move {
        tokio::time::sleep(RELEASE).await;
        gate.release();
    });
    let wire = drive(&server, "/v1/chat/completions", chat_ask()).await;
    opener.await.expect("the gate opens");
    assert_eq!(
        wire.status, 200,
        "the bound committed the headers before the refusal existed: {}",
        wire.body
    );
    assert_eq!(wire.content_type, "text/event-stream", "it is a stream");
    assert!(
        !wire.body.starts_with(": keep-alive"),
        "the grant landed inside the beat, so this is the driver's own bound and not the beat path: {}",
        wire.body
    );
    // The chat answer opens as usual - the opening frame carries the id and the
    // second, which is all [`mask`] is for - and the refusal rides it as the
    // writer's failure frame and the family's terminator.
    let body = mask(&wire.body);
    assert!(
        body.contains("\"object\": \"chat.completion.chunk\""),
        "the answer opened before the refusal landed: {body}"
    );
    assert!(
        body.ends_with(&format!(
            "data: {}\n\ndata: [DONE]\n\n",
            openai_error("invalid_request_error", &overflow(0, 0, MAX_CONTEXT))
        )),
        "the refusal's frame and the family's terminator close the stream: {body}"
    );
}

// The two edges of the bound, measured against the wall clock.

/// One answer with the two moments the bound cases measure: when its **head**
/// was on the wire and when its whole body had been read, both counted from the
/// moment the request was built - the request's birth, which is what the
/// driver's wait is bounded by.
async fn drive_timed(server: &TestServer, path: &str, body: Value) -> (Wire, Duration, Duration) {
    let birth = Instant::now();
    let request = server.build_post(path, body.to_string().into_bytes(), &[]);
    let response = server.response(request).await;
    let at_head = birth.elapsed();
    let status = response.status().as_u16();
    let headers = response.headers().clone();
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let wire = Wire {
        status,
        content_type: header_of(&headers, &CONTENT_TYPE),
        body: String::from_utf8_lossy(&bytes).into_owned(),
    };
    (wire, at_head, birth.elapsed())
}

/// A server whose one model is **cold** and whose engine start is held on
/// `gate`: the request's own load is what stands between it and its grant, so
/// its grant lands when the test releases the gate. The control wait is raised
/// over [`LATE`] - the grant is meant to arrive, late and not refused.
async fn loading(gate: Arc<Gate>) -> TestServer {
    let backend: Arc<dyn ReplicaBackend> = Arc::new(FakeBackend::builder(MODEL).gate_start(gate).build());
    TestServer::start_cold_with(&[MODEL], vec![backend], |cfg| {
        cfg.queue_beat = TIMED_BEAT;
        cfg.control_wait = Duration::from_secs(10);
    })
    .await
    .expect("the server starts")
}

/// The bound's near edge, measured: a grant that lands at the start of the beat
/// and an engine that says nothing **waits to the end of that beat** and commits
/// there - the headers do not go out at the grant, and they are not held past
/// the beat either - and the reply arrives after.
///
/// The two figures together are the deviation: `at_head >= TIMED_BEAT / 2` is
/// the wait (a driver that committed on its grant, as the route did before
/// LD0b, answers its head in milliseconds), and `at_head <= TIMED_BEAT + SLACK`
/// is its bound (a wait that ran to the engine's first event instead - Python's
/// unbounded `primed` - would answer it at [`LATE`]).
#[tokio::test]
async fn the_wait_runs_to_the_end_of_the_beat_and_no_further() {
    let gate = Gate::new();
    let server = raised(FakeCount::Skip, Some(TIMED_BEAT), Some(Arc::clone(&gate))).await;
    let opener = tokio::spawn(async move {
        tokio::time::sleep(LATE).await;
        gate.release();
    });
    let (wire, at_head, _) = drive_timed(&server, "/v1/chat/completions", chat_ask()).await;
    opener.await.expect("the gate opens");
    assert_eq!(wire.status, 200, "the bound committed the headers: {}", wire.body);
    assert_eq!(wire.content_type, "text/event-stream", "it is a stream");
    assert!(
        at_head >= TIMED_BEAT / 2,
        "the headers went out at the grant and not on the beat's bound: {at_head:?}"
    );
    assert!(
        at_head <= TIMED_BEAT + SLACK,
        "the headers waited past the beat's end: {at_head:?}"
    );
    assert!(
        !wire.body.starts_with(": keep-alive"),
        "the grant landed inside the beat, so this is the driver's own bound and not the beat path: {}",
        wire.body
    );
    assert!(
        wire.body.contains("answer of "),
        "the quiet reply still arrives: {}",
        wire.body
    );
    assert!(
        wire.body.ends_with("data: [DONE]\n\n"),
        "and the stream still ends: {}",
        wire.body
    );
}

/// The bound's far edge, measured: a grant that lands **after** the beat ended
/// commits the headers on the beat, exactly as it did before the wait existed -
/// no wait is added to a request whose headers are already out. The stream
/// carries the beat's own `: keep-alive` first, the head is on the wire a beat
/// after the birth rather than a beat after the grant, and the whole answer is
/// on it within a slack of the grant: nothing waits behind it.
#[tokio::test]
async fn a_grant_that_lands_after_the_beat_adds_no_wait() {
    let gate = Gate::new();
    let server = loading(Arc::clone(&gate)).await;
    let opener = tokio::spawn(async move {
        tokio::time::sleep(LATE).await;
        gate.release();
    });
    let (wire, at_head, at_whole) = drive_timed(&server, "/v1/chat/completions", chat_ask()).await;
    opener.await.expect("the load runs");
    assert_eq!(wire.status, 200, "the beat committed the headers: {}", wire.body);
    assert_eq!(wire.content_type, "text/event-stream", "it is a stream");
    assert!(
        at_head <= TIMED_BEAT + SLACK,
        "the head waited for the grant instead of going out on the beat: {at_head:?}"
    );
    assert!(
        wire.body.starts_with(": keep-alive"),
        "the beat did not commit this stream: {}",
        wire.body
    );
    assert!(
        at_whole <= LATE + SLACK,
        "the reply waited a beat behind its grant instead of arriving on it: {at_whole:?} against the grant at {LATE:?}"
    );
    assert!(
        wire.body.contains("answer of "),
        "the reply still arrives: {}",
        wire.body
    );
    assert!(
        wire.body.ends_with("data: [DONE]\n\n"),
        "and the stream still ends: {}",
        wire.body
    );
}

// The first event that is not a `ValueError`: `primed` holds it.

/// The death's words: the note the engine gives and the restart hint `_died`
/// adds while the router runs (`basalt @ 0db0a4faa, serve/handler.py` 449-451).
const DEATH_NOTE: &str = "the engine died mid-turn";

/// The engine whose generation answers with **one event and nothing else**: the
/// `error` is the first thing the driver's `primed` wait can read - no count, no
/// token before it. Which of the two the wait does with it is Python's class
/// question (`serve/prompt.py` 154-160, `serve/engine/errors.py`): a `ValueError`
/// is re-raised before the headers, a `RuntimeError` - a death, or the starting
/// and busy family - is held and rides the stream.
///
/// The fake has no shape for this - it answers a request with its own words or
/// holds it on a gate, and never fails inside a generation - so the generate is
/// this wrapper's own and the lifecycle rides the fake behind it (the books, the
/// start, `generating`), which is what lets the server raise the model at all.
struct FirstError {
    inner: Arc<FakeBackend>,
    /// The one event the engine's stream carries, or `None` for the holding
    /// figure: the engine takes the request, says nothing, and only lets go
    /// when its side is cancelled. A holding engine holds its **first**
    /// request only - the one under the test's eye - and answers later ones
    /// through the fake, so the case can ask what the queue does after.
    error: Option<EngineError>,
    asked: std::sync::atomic::AtomicUsize,
}

impl FirstError {
    fn new(model: &str, error: EngineError) -> Arc<Self> {
        Arc::new(Self {
            inner: FakeBackend::builder(model).build().into(),
            error: Some(error),
            asked: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// The engine that took the request and says nothing: it notices no client
    /// and releases the request only when the driver cancels it.
    fn holding(model: &str) -> Arc<Self> {
        Arc::new(Self {
            inner: FakeBackend::builder(model).build().into(),
            error: None,
            asked: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// The requests inside the engine.
    fn generating(&self) -> usize {
        self.inner.generating()
    }

    /// What the engine recorded.
    fn log(&self) -> Arc<FakeLog> {
        self.inner.log()
    }
}

impl Backend for FirstError {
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

    fn vram(&self, reserve_mib: u64) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.vram(reserve_mib)
    }

    fn exited(&self) -> impl Future<Output = Exit> + Send {
        self.inner.exited()
    }

    fn generate(
        &self,
        lease: EngineLease,
        request: GenRequest,
    ) -> impl Future<Output = EngineResult<GenStream>> + Send {
        let running = Arc::clone(&self.inner);
        let error = self.error.clone();
        let delegate = error.is_none() && self.asked.fetch_add(1, std::sync::atomic::Ordering::SeqCst) > 0;
        async move {
            if delegate {
                return running.generate(lease, request).await;
            }
            running.begin_generate();
            let (stream, producer) = channel();
            match error {
                // No count and no token: the error is the first event the
                // driver's wait can read, and the engine reports its end with
                // it.
                Some(error) => {
                    producer.error(error);
                    running.end_generate();
                    producer.end();
                }
                // The holding figure: the stream opens like any other and
                // says nothing; the request is let go only when the driver's
                // cancel lands. The bound only keeps a driver that never
                // cancels from hanging a test forever.
                None => {
                    tokio::spawn(async move {
                        let held = tokio::time::Instant::now();
                        while !producer.cancelled() && held.elapsed() < HOLD_GIVEUP {
                            tokio::time::sleep(HOLD_TICK).await;
                        }
                        running.end_generate();
                        producer.end();
                    });
                }
            }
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

/// An engine that replays a fixed list of events and ends: the shape of a
/// first event, or of the order between the count and what the engine sent
/// before it, exactly as the case names it. The lifecycle rides the fake. The
/// cases that put a `Delta` before the `Counted` deviate on purpose from
/// `GenEvent`'s once-per-request note ("a real engine counts before it
/// decodes"): they pin the wait's hold-and-replay against an engine that does
/// not, which is what `primed`'s loop is written for.
struct ScriptedEvents {
    inner: Arc<FakeBackend>,
    events: Vec<GenEvent>,
}

impl ScriptedEvents {
    fn new(events: Vec<GenEvent>) -> Arc<Self> {
        Arc::new(Self {
            inner: FakeBackend::builder(MODEL).build().into(),
            events,
        })
    }
}

impl Backend for ScriptedEvents {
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

    fn vram(&self, reserve_mib: u64) -> impl Future<Output = EngineResult<()>> + Send {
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
        let events = self.events.clone();
        async move {
            let (stream, producer) = channel();
            tokio::spawn(async move {
                for event in &events {
                    match event {
                        GenEvent::Delta(delta) => {
                            let _ = producer.delta(delta);
                        }
                        GenEvent::Counted { prompt_tokens, .. } => {
                            let _ = producer.counted(*prompt_tokens);
                        }
                        GenEvent::Done { .. } => producer.done_simple(FinishReason::Stop),
                        GenEvent::Error(error) => producer.error(error.clone()),
                    }
                    tokio::task::yield_now().await;
                }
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

/// One held token's delta, worded so a body can be asked for it.
fn held_delta(text: &str) -> GenEvent {
    GenEvent::Delta(Delta {
        content: text.to_string(),
        ..Delta::default()
    })
}

/// One priming route: its path and the streamed ask that primes it.
type RouteCase = (&'static str, fn() -> Value);

/// The three priming routes with their asks.
const THREE_ROUTES: [RouteCase; 3] = [
    ("/v1/chat/completions", chat_ask),
    ("/v1/messages", messages_ask),
    ("/v1/responses", responses_ask),
];

/// The death's `message` on the wire: the note with `_died`'s hint behind it,
/// as `flowtilla-api`'s death arm words it for a stream's frame.
fn hinted(note: &str) -> String {
    format!("{note}; the next request restarts it")
}

/// A death the `primed` wait read as the engine's first event is **held**, on
/// the two routes whose start table holds deaths through `error_map`: the answer
/// opens 200 and the death rides the stream as that route's own error frame,
/// with the hint and its own terminator (`serve/prompt.py` 158-160,
/// `serve/handler.py` 1226-1230 on Responses and 1633-1638 on Messages) - the
/// same outcome `tests/messages_ld5.rs` and `tests/responses_ld6.rs` pin for the
/// engine call's own death, reached here through the wait instead of the call.
///
/// Chat's half of the same first event is `tests/mutants_m4.rs`'s
/// `an_engine_death_that_arrives_as_the_first_event_rides_the_stream`, and the
/// `ValueError` half of the rule - the count's refusal answered *before* the
/// headers - is the case above.
#[tokio::test]
async fn a_death_held_by_the_wait_rides_the_messages_and_responses_streams() {
    let backend: Arc<dyn ReplicaBackend> = FirstError::new(
        MODEL,
        EngineError::Died {
            note: DEATH_NOTE.to_string(),
        },
    );
    let server = raised_with(backend, None).await;

    // Messages: the writer's opening writes nothing, so the death is the only
    // frame - the `api_error` frame the stream loop's own arm writes.
    let wire = drive(&server, "/v1/messages", messages_ask()).await;
    assert_eq!(wire.status, 200, "the held death opens the stream: {}", wire.body);
    assert_eq!(wire.content_type, "text/event-stream", "it is a stream");
    assert_eq!(
        wire.body,
        format!(
            "event: error\ndata: {{\"type\": \"error\", \"error\": {{\"type\": \"api_error\", \"message\": {}}}}}\n\n",
            q(&hinted(DEATH_NOTE))
        ),
        "the Messages stream's own error frame and nothing else"
    );

    // Responses: the answer opened (its `response.created` went out) before the
    // death, which is the opened answer's `response.failed` frame with the
    // `server_error` code.
    let wire = drive(&server, "/v1/responses", responses_ask()).await;
    assert_eq!(wire.status, 200, "the held death opens the stream: {}", wire.body);
    assert_eq!(wire.content_type, "text/event-stream", "it is a stream");
    assert!(
        wire.body.contains("event: response.created"),
        "the answer opened before the death: {}",
        wire.body
    );
    assert!(
        wire.body.contains("event: response.failed"),
        "the death is the opened answer's `response.failed`: {}",
        wire.body
    );
    let failed = wire
        .body
        .split("event: response.failed")
        .nth(1)
        .unwrap_or_default()
        .to_string();
    assert!(
        failed.contains(&q(&hinted(DEATH_NOTE))),
        "the death note with `_died`'s hint: {failed}"
    );
    assert!(
        failed.contains("\"server_error\""),
        "the loop passes the `server_error` code: {failed}"
    );
}

/// The other `RuntimeError` of the wait - and the one `error_map` alone gets
/// wrong: the child engine's own HTTP 503 is its **starting/busy** signal, which
/// Python raises as `EngineStarting`, `GpuBusy` or `ModelUnavailable`
/// (`serve/engine/errors.py` 36, 74, 45). None of them is a `ValueError`, so
/// `primed` holds it (`serve/prompt.py` 158-160) and it rides the opened stream;
/// and because the classification runs before a route's Start cell is asked, all
/// three priming routes agree on it - `routes::turn`'s `raised_as_value_error`
/// and not `error_map::messages_start`'s or `responses_start`'s 500 cell decides
/// (`flowtilla-api`'s status table reads the same 503 as the starting signal,
/// which is why the frame carries it unbitten).
///
/// The message carries **no** restart hint: the engine is not dead, it is
/// loading, and `flowtilla-api`'s 503 arm adds none.
#[tokio::test]
async fn a_starting_error_held_by_the_wait_rides_all_three_priming_streams() {
    const LOADING: &str = "the engine is still loading";
    let backend: Arc<dyn ReplicaBackend> = FirstError::new(
        MODEL,
        EngineError::Failed {
            status: Some(503),
            kind: "server_error".to_string(),
            message: LOADING.to_string(),
        },
    );
    let server = raised_with(backend, None).await;

    let wire = drive(&server, "/v1/chat/completions", chat_ask()).await;
    assert_eq!(
        wire.status, 200,
        "a starting error is not a `ValueError`, so it is held: {}",
        wire.body
    );
    assert_eq!(
        wire.content_type, "text/event-stream",
        "the headers went out on the held error"
    );
    let frame = format!("data: {}\n\n", openai_error("server_error", LOADING));
    assert!(
        wire.body.starts_with("data: {\"id\": \"chatcmpl-"),
        "the answer opened with its own chunk: {}",
        wire.body
    );
    assert!(
        wire.body.contains(frame.as_str()),
        "then the stream's own failure frame: {}",
        wire.body
    );
    assert!(
        wire.body.ends_with("data: [DONE]\n\n"),
        "and the terminator: {}",
        wire.body
    );

    let wire = drive(&server, "/v1/messages", messages_ask()).await;
    assert_eq!(wire.status, 200, "the same held error on Messages: {}", wire.body);
    assert_eq!(
        wire.body,
        format!(
            "event: error\ndata: {{\"type\": \"error\", \"error\": {{\"type\": \"api_error\", \"message\": {}}}}}\n\n",
            q(LOADING)
        ),
        "the Messages stream's own error frame and nothing else"
    );

    let wire = drive(&server, "/v1/responses", responses_ask()).await;
    assert_eq!(wire.status, 200, "the same held error on Responses: {}", wire.body);
    assert!(
        wire.body.contains("event: response.created"),
        "the answer opened before the error: {}",
        wire.body
    );
    let failed = wire
        .body
        .split("event: response.failed")
        .nth(1)
        .unwrap_or_default()
        .to_string();
    assert!(
        failed.contains(&q(LOADING)),
        "the opened answer's `response.failed` carries the engine's own words: {failed}"
    );

    // Neither the hint nor the death's words anywhere on the three answers.
    for route in ["/v1/chat/completions", "/v1/messages", "/v1/responses"] {
        let ask = match route {
            "/v1/chat/completions" => chat_ask(),
            "/v1/messages" => messages_ask(),
            _ => responses_ask(),
        };
        let wire = drive(&server, route, ask).await;
        assert!(
            !wire.body.contains("restarts it"),
            "{route}: a loading engine is not a death: {}",
            wire.body
        );
    }
}

/// The Basalt engine's ERR line as a `Failed` with no status: `kind
/// "engine_error"` is the seam that tells it from the generic child's transport
/// failures, which carry the same missing status (`basalt/backend/
/// session_map.rs` 180, 248) but are Python's `EngineDied` - a `RuntimeError`,
/// held. Python's `EngineError(ValueError)` (`serve/engine/errors.py` 57): a
/// `ValueError`, so `primed` re-raises it before the headers.
const ERR_MESSAGE: &str = "the engine failed this request for a reason of its own";

/// The generic child's refused connect: the same `status: None`, the kind
/// `"transport"` (`openai_child/backend.rs` 671-683 `error_may_mean_death` -
/// the adapter reads it as a possible death). The nearest Python is its own
/// engine's connection breaking: `EngineDied(RuntimeError)` (`serve/engine/
/// errors.py` 24), held by `primed`, and a breaking mid-stream connection is
/// the chat loop's `EngineDied` arm (handler 1131-1132): the `_died` frame.
const TRANSPORT_MESSAGE: &str = "connection refused";

/// The Responses four-key body with the `null` the Python writes for a cell
/// that names no `param` or `code` (`flowtilla_api::responses::request::
/// error_body`'s `json_or_null`).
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

/// The generic child's two request faults - a tool's `parameters_json` that is
/// not valid JSON and a `tool_choice` naming a tool the request does not offer
/// (`openai_child/stream.rs` 674 and 765) - are the `request_err` ValueError:
/// a `Failed` carrying its 400 (`serve/engine/process.py` 200-209, whose
/// `REQUEST_ERRS` line is a 400), and `do_POST` answers a ValueError 400 with
/// the request's own words (`serve/handler.py` 863-867). `primed` re-raises a
/// ValueError before the headers, so either one read as the engine's **first
/// event** is refused - a 400 body, the route's own refusal shape with the
/// engine's words, and not a 200 stream (`serve/prompt.py` 154-157).
/// The real generic child delivers exactly this shape: its `forward` reports
/// the body-building failure as the stream's terminal report, before it
/// connects, so the fault is a **first event** and not a `generate` return -
/// `tests/turn_ld0b_child_faults.rs` drives that real path against the fake
/// upstream.
#[tokio::test]
async fn a_request_fault_as_the_first_event_is_refused_with_a_400_before_the_headers() {
    for message in [
        "tool \"broken\" has a parameters_json that is not valid JSON: expected value at line 1 column 1",
        "the request chooses the tool \"nope\", which it does not offer",
    ] {
        let backend = ScriptedEvents::new(vec![GenEvent::Error(EngineError::Failed {
            status: Some(400),
            kind: "invalid_request_error".to_string(),
            message: message.to_string(),
        })]);
        let server = raised_with(backend, None).await;
        for (path, ask) in THREE_ROUTES {
            let wire = drive(&server, path, ask()).await;
            assert_eq!(
                wire.status, 400,
                "{path}: the request's fault is refused at its own 400: {}",
                wire.body
            );
            assert_eq!(
                wire.content_type, "application/json",
                "{path}: a refusal before the headers is a body and not a stream"
            );
            assert!(
                !wire.body.starts_with("data: "),
                "{path}: no SSE frame went out before it: {}",
                wire.body
            );
            let want = if path == "/v1/responses" {
                responses_error_nulls(message, "invalid_request_error", Some("input"), None)
            } else {
                openai_error("invalid_request_error", message)
            };
            assert_eq!(
                wire.body, want,
                "{path}: the route's own refusal body, the request's words"
            );
        }
    }
}

/// A `Failed { status: None, kind: "engine_error" }` read as the engine's
/// **first event** is Python's `EngineError(ValueError)`: `primed` re-raises it
/// before the headers (`serve/prompt.py` 154-157), and `do_POST` answers the
/// family - handler.py 851-856's 500 - with the route's own refusal body. The
/// `kind` is what separates it from the generic child's identically
/// status-less transport failure below: the classification reads the kind, not
/// the missing status.
#[tokio::test]
async fn a_basalt_err_line_as_the_first_event_is_refused_before_the_headers() {
    let backend = ScriptedEvents::new(vec![GenEvent::Error(EngineError::Failed {
        status: None,
        kind: "engine_error".to_string(),
        message: ERR_MESSAGE.to_string(),
    })]);
    let server = raised_with(backend, None).await;
    for (path, ask) in THREE_ROUTES {
        let wire = drive(&server, path, ask()).await;
        assert_eq!(
            wire.status, 500,
            "{path}: the ERR line is `EngineError(ValueError)`: refused, not a 200 stream: {}",
            wire.body
        );
        assert_eq!(
            wire.content_type, "application/json",
            "{path}: a refusal before the headers is a body and not a stream"
        );
        assert!(
            !wire.body.starts_with("data: "),
            "{path}: no SSE frame went out before it: {}",
            wire.body
        );
        let want = if path == "/v1/responses" {
            responses_error_nulls(ERR_MESSAGE, "server_error", None, Some("server_error"))
        } else {
            openai_error("server_error", ERR_MESSAGE)
        };
        assert_eq!(wire.body, want, "{path}: the route's own refusal body");
    }
}

/// A generic child's connect failure read as the engine's **first event** is
/// NOT a `ValueError`: its `status: None` shares nothing with the Basalt ERR
/// line but the missing status - the kind names a broken connection, Python's
/// `EngineDied(RuntimeError)` (`serve/engine/errors.py` 24), and Python's
/// primed holds it (`later = e`, `serve/prompt.py` 158-160) for the loop's own
/// death arm to write (handler 1131-1132, 1226-1230, 1633-1635). The answer is
/// the 200, the route's own error frame with the `_died`-family wording, and
/// its terminator.
#[tokio::test]
async fn a_generic_connect_failure_as_the_first_event_rides_the_stream() {
    let backend = ScriptedEvents::new(vec![GenEvent::Error(EngineError::Failed {
        status: None,
        kind: "transport".to_string(),
        message: TRANSPORT_MESSAGE.to_string(),
    })]);
    let server = raised_with(backend, None).await;
    for (path, ask) in THREE_ROUTES {
        let wire = drive(&server, path, ask()).await;
        assert_eq!(
            wire.status, 200,
            "{path}: a broken connection is a death, held and ridden: {}",
            wire.body
        );
        assert!(
            wire.body.contains(&q(TRANSPORT_MESSAGE)),
            "{path}: the frame carries the engine's own words: {}",
            wire.body
        );
        assert!(
            !wire.body.contains("restarts it"),
            "{path}: a transport failure is not a death that restarts the engine: {}",
            wire.body
        );
    }
    // The chat answer keeps its terminator behind the frame, the Responses
    // answer its `response.failed`.
    let chat = drive(&server, "/v1/chat/completions", chat_ask()).await;
    assert!(
        chat.body.ends_with("data: [DONE]\n\n"),
        "the ridden stream still ends: {}",
        chat.body
    );
    let responses = drive(&server, "/v1/responses", responses_ask()).await;
    assert!(
        responses.body.contains("event: response.failed"),
        "the opened answer says it failed: {}",
        responses.body
    );
}

/// Python's `primed` holds **every** event it reads while the count is unknown
/// - `while not tokens_known(prompt): held.append(next(events))` (`serve/
/// prompt.py` 144-147) - not just an error, and the replay yields them all,
/// first, in order. A token the engine sent before its count is therefore the
/// stream's first frame once the headers go out, exactly as if the wait had
/// never looked.
#[tokio::test]
async fn a_delta_held_before_the_count_is_the_streams_first_frame() {
    let backend = ScriptedEvents::new(vec![
        held_delta("held"),
        GenEvent::Counted {
            prompt_tokens: 9,
            max_new_engine: None,
        },
        GenEvent::Done {
            finish_reason: FinishReason::Stop,
            usage: Usage::default(),
            timings: Timings::default(),
            stop_sequence: None,
        },
    ]);
    let server = raised_with(backend, None).await;
    for (path, ask) in THREE_ROUTES {
        let wire = drive(&server, path, ask()).await;
        assert_eq!(wire.status, 200, "{path}: the count came: {}", wire.body);
        assert!(
            wire.body.contains("held"),
            "{path}: the held token is the answer's first content: {}",
            wire.body
        );
    }
}

/// This event order **breaks IR-11** (`crates/flowtilla-engine/src/generate.rs`
/// 611-615: the `Counted` - or the count's refusal, arriving as its `Error` -
/// precedes any `Delta`): a conforming engine cannot emit a token ahead of the
/// count's refusal. What this test pins is the graceful behaviour of the wait
/// for an engine that breaks IR-11, not a normal ordering: the held token keeps
/// its place and precedes the error, and the error of a stream that had already
/// begun rides the opened stream (Python's `_sse` precedes its consume loop,
/// and its `except ValueError` arms - chat 1135-1136, Responses 1226-1230,
/// Messages 1636-1638, golden `a_mid_stream_engine_failure_is_the_api_error_
/// str_e` - write the error into the stream, whatever the wait had held). The
/// count's refusal answered *before* the headers is the one read with nothing
/// held: the case above's sibling `the_count_refusal_is_answered_before_the_
/// headers_on_the_three_priming_routes`.
#[tokio::test]
async fn a_refusal_behind_held_events_rides_the_stream_after_them() {
    let backend = ScriptedEvents::new(vec![
        held_delta("held"),
        GenEvent::Error(EngineError::Failed {
            status: Some(400),
            kind: "context_length_exceeded".to_string(),
            message: "the prompt needs 9999 tokens; the context holds 4096".to_string(),
        }),
    ]);
    let server = raised_with(backend, None).await;
    for (path, ask) in THREE_ROUTES {
        let wire = drive(&server, path, ask()).await;
        assert_eq!(
            wire.status, 200,
            "{path}: an answer whose events had begun is not refused by a later error: {}",
            wire.body
        );
        let delta_at = wire
            .body
            .find("held")
            .unwrap_or_else(|| panic!("{path}: the held token rode first: {}", wire.body));
        let error_at = wire
            .body
            .find("9999 tokens")
            .unwrap_or_else(|| panic!("{path}: the error rode behind it: {}", wire.body));
        assert!(
            delta_at < error_at,
            "{path}: the wait's held events come first, the error behind: {}",
            wire.body
        );
        assert!(
            !wire.body.contains("restarts it"),
            "{path}: a refusal is no death: {}",
            wire.body
        );
    }
}

/// A client that leaves **while the driver waits** for the engine's first event
/// ends the turn: the wait's `Gone` arm cancels the request and hands the turn
/// back to the router - once, and now rather than when the wait's bound or the
/// engine's own give-up runs out. The fast window ([`LEAVE_FAST`], far inside
/// [`HOLD_GIVEUP`]) is what pins the *now*: a wait that stops watching the
/// client still unwinds eventually - through the engine's give-up and the
/// stream's end - so only the timing tells the two apart.
///
/// The figures of that: the engine took the request exactly once and gave it
/// back exactly once (`("gen", ..)` and `("done", ..)`, and nothing inside it
/// left), the router has its replica back (`/v1/unload`, which a turn still
/// standing answers 409 `model_busy`) and serves the next request instead of
/// queueing it behind the one that left. The beat of this case is
/// [`BEAT_LONG`], so the read of the free replica is seconds and not the wait's
/// own bound: a wait that did not notice the leave holds the replica for the
/// whole 30 s and fails it.
///
/// What the case cannot see is a *second* report of the one turn: the router
/// answers that with a stale-lease log line and nothing else
/// (`flowtilla_router::schedule::on_request_ended`), which is why the end-once
/// contract lives in `TurnGuard` itself (`routes::turn`, whose `Drop` asserts
/// it) - the same note `tests/chat.rs`'s `a_granted_request_is_left_exactly_once`
/// carries. What the case pins is the leave the router does see: one turn taken,
/// one handed back, and the queue moving on.
#[tokio::test]
async fn a_client_that_leaves_during_the_wait_hands_its_turn_back_once() {
    // The holding engine notices no client: the driver's wait and its cancel
    // are the only way this request ever leaves the engine, which is what the
    // case is about.
    let backend = FirstError::holding(MODEL);
    // The beat bounds the wait and stands far longer than the leave takes: the
    // leave is *inside* the wait, with the headers not yet out.
    let server = raised_with(Arc::clone(&backend) as Arc<dyn ReplicaBackend>, Some(BEAT_LONG)).await;
    let waiting = tokio::spawn({
        let driver = server.driver();
        async move {
            let req = driver.build_post("/v1/chat/completions", chat_ask().to_string().into_bytes(), &[]);
            driver.response(req).await
        }
    });
    // The request is inside the engine, held: nothing was counted and nothing
    // errored, so the wait has nothing to read and the handler has no answer
    // to hand back yet.
    assert!(
        poll_until(|| backend.generating() == 1).await,
        "the request never reached the engine: {:?}",
        backend.log().tuples()
    );
    // The client leaves: dropping the request's task is what a disconnect does
    // to a handler that has not answered, and the driver's wait is the one
    // thing watching for it.
    waiting.abort();
    let _ = waiting.await;
    assert!(
        poll_until_in(LEAVE_FAST, || backend.generating() == 0).await,
        "the left request was not cancelled in the engine within the fast          window (a wait that does not watch the client only unwinds when the          engine gives up): {:?}",
        backend.log().tuples()
    );
    let tuples = backend.log().tuples();
    let taken = tuples
        .iter()
        .filter(|tuple| **tuple == ("gen".to_string(), MODEL.to_string()))
        .count();
    let left = tuples
        .iter()
        .filter(|tuple| **tuple == ("done".to_string(), MODEL.to_string()))
        .count();
    assert_eq!(taken, 1, "the request went to the engine once: {tuples:?}");
    assert_eq!(left, 1, "the request left the engine once: {tuples:?}");
    // The router's books carry no turn on the replica either, in the same
    // window: `/v1/unload` answers 200, not the 409 of a turn still standing.
    let unload_at = tokio::time::Instant::now();
    let (status, body) = loop {
        let answer = server
            .post_json("/v1/unload", json!({"model": MODEL}).to_string().into_bytes(), &[])
            .await;
        if answer.0 == 200 || unload_at.elapsed() >= LEAVE_FAST {
            break answer;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    assert_eq!(status, 200, "the left request kept its turn: {body}");
    // And the queue moved on: the next request is served and does not end
    // behind the one that left.
    let next = drive(&server, "/v1/chat/completions", chat_ask()).await;
    assert_eq!(next.status, 200, "the next request is answered: {}", next.body);
    assert!(next.body.ends_with("data: [DONE]\n\n"), "and it ends: {}", next.body);
}

/// [`poll_until`] inside a shorter window: the figure a leave must land in.
async fn poll_until_in(budget: Duration, test: impl Fn() -> bool) -> bool {
    let start = tokio::time::Instant::now();
    while start.elapsed() < budget {
        if test() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    test()
}

/// Poll `test` every 10 ms for 3 s: the fake's `generating` and the router's
/// books move inside their own tasks, so a case that reads them follows the
/// state instead of sleeping a figure that has to be beaten.
async fn poll_until(test: impl Fn() -> bool) -> bool {
    for _ in 0..300 {
        if test() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    false
}
