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

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::to_bytes;
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderMap, HeaderName};
use flowtilla_engine::fake::{FakeBackend, FakeCount};
use flowtilla_engine::fake_api::Gate;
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
    let backend: Arc<dyn ReplicaBackend> = Arc::new(builder.build());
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
/// route's own body, and no SSE byte anywhere.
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
