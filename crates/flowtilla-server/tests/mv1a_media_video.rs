//! MV1a step 3b: the video faults of `_check_videos`, refused at the generation's
//! start on all three generation routes, right after the image faults of step 3.
//!
//! Python refuses them in `Service._check_videos` (basalt @ 0db0a4faa
//! `serve/service.py` 1446-1464), which `_prepare` 1515-1522 calls after
//! `_check_images` and only for a conversation that holds a video, and every
//! refusal goes out as a `ValueError` from `_refuse_images` 2725-2728. Then
//! `_encode_media` 1543-1544 runs `_video_state_check` 1466-1470. The faults, in
//! order:
//!
//! * (a) the model has no vision: `this server was started without image input
//!   (--vision), so it cannot read videos`;
//! * (b) the model reads no video: `this model reads no video`;
//! * (c) per video item, in prompt order: a system turn's video
//!   (`a system prompt cannot hold a video`), a tool result's video
//!   (`a tool result cannot hold a video`), an empty source
//!   (`video_source.USAGE`, `serve/engine/image_source.py` 73), an `fps` that is
//!   a bool, no number or outside `0 < fps <= 60`, and a `max_frames` that is a
//!   bool, no whole number or outside `4..=768` - each of the last two repeated
//!   with the raw value's Python `repr`;
//! * (d) the server cannot read video: `this server cannot read video: <reason>`.
//!
//! (a) fires only on a KNOWN `vision == false`, and (b) and (d) only on facts
//! the server holds: since MV1b slice 1 the start-up wiring fills `dialect.video_pad`
//! (`EngineFacts::reads_video`) and the encoder's `VIDEO ` line state
//! (`EngineFacts::video_state`), and the facts section below shows both firing -
//! a model whose facts hold no record still skips them, as before. The per-item faults (c) do not ask the server for a fact and always
//! refuse.
//!
//! WHERE it runs is step 3's rule unchanged: inside `prepare`, after the grant
//! and before the engine, so a refusal of a stream that waited past its queue
//! beat rides the route's after-beat error frame (`serve/handler.py` 418-430).
//! The Responses route's own translation refuses an empty `video_url` one step
//! earlier (`serve/api/responses.py` 98-103), so its empty source is answered
//! before the turn there; that answer and the route's shape for the rest are
//! pinned.
//!
//! Requests run in-process through axum's tower `oneshot` (reqwest is banned
//! here), as the other route tests do.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::sync::Arc;
use std::time::Duration;

use axum::body::to_bytes;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::fake_api::Gate;
use flowtilla_router::api::{ModelId, ReplicaBackend, ReplicaId};
use flowtilla_server::facts::{EngineFacts, Facts};
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

/// The model every request names: one alias, one replica, one slot.
const MODEL: &str = "vid";

/// `_check_images`' first refusal (`serve/service.py` 1507-1508) - the words of
/// the IMAGE fault, which win over the video faults of the same request.
const NO_VISION: &str = "this server was started without image input (--vision), so it cannot read images";

/// `_check_videos`' first refusal (`serve/service.py` 1446-1464).
const NO_VISION_VIDEOS: &str = "this server was started without image input (--vision), so it cannot read videos";

/// `_check_images`' third refusal (`serve/engine/image_source.py` 34), the words
/// of the image fault that wins over the video faults.
const IMAGE_USAGE: &str = "an image must be a data: URL, an http(s) URL or a local file path";

/// `_check_images`' second refusal (`serve/service.py` 1509-1510), for the order
/// pair that answers the image's system fault before the video's.
const SYSTEM_IMAGE: &str = "a system prompt cannot hold an image";

/// `_check_videos`' per-item refusal for a system turn (`serve/service.py` 1446-1464).
const SYSTEM_VIDEO: &str = "a system prompt cannot hold a video";

/// `_check_videos`' per-item refusal for a tool result (`serve/service.py` 1446-1464).
const TOOL_VIDEO: &str = "a tool result cannot hold a video";

/// The usage of `video_source` (`serve/engine/image_source.py` 73), the empty
/// source's refusal (`serve/service.py` 1446-1464).
const VIDEO_USAGE: &str = "a video must be a data: URL, an http(s) URL or a local file path";

/// The start of `fps`' refusal (`serve/service.py` 1446-1464), the raw value's
/// Python `repr` after it.
const FPS_FAULT: &str = "a video's fps must be a number above 0 and at most 60, not ";

/// The start of `max_frames`' refusal (`serve/service.py` 1446-1464), the raw
/// value's Python `repr` after it.
const FRAMES_FAULT: &str = "a video's max_frames must be a whole number from 4 to 768, not ";

/// `_check_videos`' second refusal (`serve/service.py` 1451-1452): the model's
/// dialect reads no video.
const NO_VIDEO: &str = "this model reads no video";

/// The start of `_video_state_check`' refusal (`serve/service.py` 1466-1470),
/// the encoder's own reason after it.
const VIDEO_STATE: &str = "this server cannot read video: ";

/// A video source the encoder can read, so a test of (a), (b) or a per-item
/// fault asks only about that.
const DATA: &str = "data:image/png;base64,iVBORw0KGgo=";
const VDATA: &str = "data:video/mp4;base64,AAAA";

/// The `OpenAI` Chat Completions route.
const CHAT: &str = "/v1/chat/completions";
/// The `Anthropic` Messages route.
const MESSAGES: &str = "/v1/messages";
/// The `OpenAI` Responses route.
const RESPONSES: &str = "/v1/responses";

/// The three generation routes, in the order Python's `do_POST` reaches them.
const ROUTES: [&str; 3] = [CHAT, MESSAGES, RESPONSES];

/// The beat's comment, written verbatim as Python writes it
/// (`serve/handler.py` 1068-1070).
const BEAT: &str = ": keep-alive\n\n";

// The engines and the servers - step 3's helpers, kept in this file so each
// suite stands alone.

/// A one-model engine. The vision the check reads is not the engine's capability
/// but the server's own record of Python's `svc.vision is not None`
/// (`serve/service.py` 1507) - `Facts::vision`, which `routes::turn` reads
/// through `ServerConfig::engine_facts` - so the flag is set with the config.
fn backend() -> Arc<FakeBackend> {
    Arc::new(FakeBackend::builder(MODEL).build())
}

/// The config's half of a model with image input on: the facts every model
/// answers with. The video facts stay unfilled here - no `reads_video` entry, no
/// `VIDEO ` watch - which is the "no record" shape the facts section's last two
/// tests show skipping.
fn facts(vision: bool) -> EngineFacts {
    EngineFacts::from_fn(move |_| {
        Some(Facts {
            vision: Some(vision),
            ..Facts::default()
        })
    })
}

/// The config's half of a model with image input on AND its video facts filled
/// the way the start-up wiring fills them (MV1b slice 1): the `reads_video` map
/// entry and the replica's `VIDEO ` line watch. `state` is the watch's value -
/// `None` for no watch at all (an engine with no `VIDEO ` line), `Some(None)`
/// for a watch the engine has not filled yet, `Some(Some(text))` for the line as
/// it read. The sender rides out so the watch stays live for the test's
/// requests.
// The double Option is the record's own shape: `None` for no watch, `Some(None)`
// for a watch the engine has not filled, `Some(Some(text))` for the line as it
// read (the same shape `EngineFacts::video_state` answers).
#[allow(clippy::option_option, reason = "the record's own shape: no watch, unspoken, said")]
fn video_facts(
    vision: bool,
    reads_video: Option<bool>,
    state: Option<Option<String>>,
) -> (EngineFacts, Option<tokio::sync::watch::Sender<Option<String>>>) {
    let reads = reads_video
        .map(|value| std::collections::BTreeMap::from([(ModelId(1), value)]))
        .unwrap_or_default();
    let mut video = std::collections::BTreeMap::new();
    let mut sender = None;
    if let Some(value) = state {
        let (tx, rx) = tokio::sync::watch::channel(value);
        video.insert(ReplicaId(1), rx);
        sender = Some(tx);
    }
    let facts = EngineFacts::from_fn(move |_| {
        Some(Facts {
            vision: Some(vision),
            ..Facts::default()
        })
    })
    .with_reads_video(reads)
    .with_video(video);
    (facts, sender)
}

/// A server of one raised engine with its video facts filled: the model's
/// `reads_video` and the replica's `VIDEO ` watch as given.
#[allow(clippy::option_option, reason = "the record's own shape: no watch, unspoken, said")]
async fn raised_with_video_facts(
    vision: bool,
    reads_video: Option<bool>,
    state: Option<Option<String>>,
) -> (TestServer, Option<tokio::sync::watch::Sender<Option<String>>>) {
    let (facts, sender) = video_facts(vision, reads_video, state);
    let server = TestServer::start_with(&[MODEL], vec![backend() as Arc<dyn ReplicaBackend>], move |cfg| {
        cfg.engine_facts = facts;
    })
    .await
    .expect("server");
    server.raise().await.expect("the engine starts");
    (server, sender)
}

/// A server of one raised engine, its model answering with `--vision` on or off.
async fn raised(vision: bool) -> TestServer {
    let server = TestServer::start_with(&[MODEL], vec![backend() as Arc<dyn ReplicaBackend>], |cfg| {
        cfg.engine_facts = facts(vision);
    })
    .await
    .expect("server");
    server.raise().await.expect("the engine starts");
    server
}

/// A server of one raised engine whose model carries NO facts: `ServerConfig`'s
/// own `engine_facts`, the `None` every production server answers with until LC5b
/// and PK2 fill the facts for every model.
async fn raised_without_facts() -> TestServer {
    let server = TestServer::start(&[MODEL], vec![backend() as Arc<dyn ReplicaBackend>])
        .await
        .expect("server");
    server.raise().await.expect("the engine starts");
    server
}

/// A server whose model carries static facts that hold NO vision record - the
/// generic adapter's shape since ENGINE-FACTS P3 (`booked_facts` answers
/// `vision: None`: Flowtilla wires no vision of its own for a generic engine, and
/// the engine answers on its own). The facts answer the routes; the media check
/// holds no vision record to gate on.
async fn raised_with_facts_without_vision() -> TestServer {
    let server = TestServer::start_with(&[MODEL], vec![backend() as Arc<dyn ReplicaBackend>], |cfg| {
        cfg.engine_facts = EngineFacts::from_fn(|_| {
            Some(Facts {
                engine: String::new(),
                model_path: Some("/packs/generic-model.gguf".to_string()),
                ..Facts::default()
            })
        });
    })
    .await
    .expect("server");
    server.raise().await.expect("the engine starts");
    server
}

/// A server whose model starts cold behind `gate`: the first request loads it and
/// stands in the queue while the load is held, so everything behind it waits for
/// its turn - the state a busy model is in. `beat` is the queue's beat and `wait`
/// the bound of the wait for a grant.
async fn gated(gate: &Arc<Gate>, vision: bool, beat: Duration, wait: Duration) -> TestServer {
    let engine = Arc::new(FakeBackend::builder(MODEL).gate_start(Arc::clone(gate)).build());
    TestServer::start_cold_with(&[MODEL], vec![Arc::clone(&engine) as Arc<dyn ReplicaBackend>], |cfg| {
        cfg.queue_beat = beat;
        cfg.control_wait = wait;
        cfg.engine_facts = facts(vision);
    })
    .await
    .expect("server")
}

// The request bodies. The conversation is a user turn of `parts`, optionally a
// system turn before it, streamed or collected - step 3's shapes.

/// `POST /v1/chat/completions`: the `OpenAI` part shapes.
fn chat_body(parts: Vec<Value>, system: Vec<Value>, stream: bool) -> Value {
    let mut messages = Vec::new();
    if !system.is_empty() {
        messages.push(json!({"role": "system", "content": Value::Array(system)}));
    }
    messages.push(json!({"role": "user", "content": Value::Array(parts)}));
    let mut body = json!({"model": MODEL, "messages": messages});
    if stream {
        body["stream"] = json!(true);
    }
    body
}

/// `POST /v1/messages`: the `Anthropic` block shapes. The system turn rides the
/// request's own `system` field, which `anthropic_to_messages` puts first
/// (`serve/frontend.py` 778-781).
fn messages_body(parts: Vec<Value>, system: Vec<Value>, stream: bool) -> Value {
    let mut body = json!({"model": MODEL, "messages": [{"role": "user", "content": Value::Array(parts)}]});
    if !system.is_empty() {
        body["system"] = Value::Array(system);
    }
    if stream {
        body["stream"] = json!(true);
    }
    body
}

/// `POST /v1/responses`: the `Responses` content-part shapes. The system turn is
/// the request's `instructions`, which `input_messages` puts first
/// (`serve/api/responses.py` 161-164).
fn responses_body(parts: Vec<Value>, system: Vec<Value>, stream: bool) -> Value {
    let mut body =
        json!({"model": MODEL, "input": [{"type": "message", "role": "user", "content": Value::Array(parts)}]});
    if !system.is_empty() {
        body["instructions"] = Value::Array(system);
    }
    if stream {
        body["stream"] = json!(true);
    }
    body
}

/// One route's body for one conversation.
fn body_for(route: &str, parts: Vec<Value>, system: Vec<Value>, stream: bool) -> Value {
    match route {
        MESSAGES => messages_body(parts, system, stream),
        RESPONSES => responses_body(parts, system, stream),
        _ => chat_body(parts, system, stream),
    }
}

/// A text part in the route's own spelling.
fn text(route: &str) -> Value {
    let kind = if route == RESPONSES { "input_text" } else { "text" };
    json!({"type": kind, "text": "hi"})
}

/// An image part with a source the encoder can read.
fn image(route: &str) -> Value {
    match route {
        MESSAGES => json!({"type": "image", "source": {"type": "url", "url": DATA}}),
        RESPONSES => json!({"type": "input_image", "image_url": DATA}),
        _ => json!({"type": "image_url", "image_url": DATA}),
    }
}

/// An image part whose source reads as empty, as step 3's helper.
fn empty_image(route: &str) -> Value {
    match route {
        MESSAGES => json!({"type": "image", "source": {"type": "url", "url": ""}}),
        RESPONSES => json!({"type": "input_image", "image_url": ""}),
        _ => json!({"type": "image_url", "image_url": 5}),
    }
}

/// A video part with a source the encoder can read: `_video_item`'s three
/// spellings (`serve/frontend.py` 216-241).
fn video(route: &str) -> Value {
    match route {
        MESSAGES => json!({"type": "video", "source": {"type": "url", "url": VDATA}}),
        RESPONSES => json!({"type": "input_video", "video_url": VDATA}),
        _ => json!({"type": "video_url", "video_url": VDATA}),
    }
}

/// A video part whose source reads as empty: `_video_source` hands a truthy
/// non-string source on as `""` (`serve/frontend.py` 182-215), and an empty URL
/// is empty.
fn empty_video(route: &str) -> Value {
    match route {
        MESSAGES => json!({"type": "video", "source": {"type": "url", "url": ""}}),
        RESPONSES => json!({"type": "input_video", "video_url": ""}),
        _ => json!({"type": "video_url", "video_url": 7}),
    }
}

/// A readable video carrying one raw sampling option, at the part level - the
/// holder `_video_item` reads first (`serve/frontend.py` 238).
fn video_opt(route: &str, key: &str, value: Value) -> Value {
    let mut part = video(route);
    part[key] = value;
    part
}

// The conversations the refusals are shown on, as whole bodies.

/// A user turn of a text part and a readable video.
fn video_request(route: &str, stream: bool) -> Value {
    body_for(route, vec![text(route), video(route)], vec![], stream)
}

/// A user turn of a text part and a video whose source reads as empty.
fn empty_video_request(route: &str, stream: bool) -> Value {
    body_for(route, vec![text(route), empty_video(route)], vec![], stream)
}

/// A user turn of a text part, and a system turn holding a readable video.
fn system_video_request(route: &str, stream: bool) -> Value {
    body_for(route, vec![text(route)], vec![text(route), video(route)], stream)
}

/// A conversation whose only video rides a tool result: the tool turn of each
/// route (`openai_to_messages` keeps a `tool` message's content, `frontend.py`
/// 790-814 makes a `tool_result` block one, and `input_messages` makes a
/// `function_call_output` item one).
fn tool_video_request(route: &str, stream: bool) -> Value {
    let mut body = match route {
        CHAT => json!({"model": MODEL, "messages": [
            {"role": "user", "content": [text(CHAT)]},
            {"role": "tool", "tool_call_id": "c1", "content": [video(CHAT)]},
        ]}),
        MESSAGES => json!({"model": MODEL, "messages": [
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "c1", "content": [video(MESSAGES)]},
            ]},
        ]}),
        _ => json!({"model": MODEL, "input": [
            {"type": "function_call_output", "call_id": "c1", "output": [video(RESPONSES)]},
        ]}),
    };
    if stream {
        body["stream"] = json!(true);
    }
    body
}

/// A user turn with an image and a video, both readable: the faults that ask the
/// same question answer on the image first.
fn image_and_video_request(route: &str, stream: bool) -> Value {
    body_for(route, vec![text(route), image(route), video(route)], vec![], stream)
}

/// An empty image source in the user turn and a video in the system turn: the
/// image fault (c) over the video fault of a system turn.
fn empty_image_and_system_video_request(route: &str, stream: bool) -> Value {
    body_for(
        route,
        vec![text(route), empty_image(route)],
        vec![text(route), video(route)],
        stream,
    )
}

/// A video in the user turn and an image in the system turn: even the video
/// FIRST does not move the image's system fault after it.
fn video_and_system_image_request(route: &str, stream: bool) -> Value {
    body_for(
        route,
        vec![text(route), video(route)],
        vec![text(route), image(route)],
        stream,
    )
}

/// A system-turn video that also asks for `fps: 0`: the per-item order answers
/// the turn's role first.
fn system_video_bad_fps_request(route: &str, stream: bool) -> Value {
    body_for(
        route,
        vec![text(route)],
        vec![text(route), video_opt(route, "fps", json!(0))],
        stream,
    )
}

// The answers - step 3's shapes.

/// The 400 chat and Messages answer a media fault with, the `OpenAI` two-key
/// body of `serve/handler.py` 863-867 (for Messages it is the route's own `Start`
/// cell of the same lines, over `serve/prompt.py` 136-162).
fn refused(message: &str) -> Value {
    json!({"error": {"type": "invalid_request_error", "message": message}})
}

/// The 400 `/v1/responses` answers a start fault of the prompt with: the
/// `ValueError` re-thrown as `ResponsesError(str(e), "input", ...)`
/// (`serve/handler.py` 1300-1302).
fn responses_refused(message: &str) -> Value {
    json!({"error": {
        "message": message,
        "type": "invalid_request_error",
        "param": "input",
        "code": Value::Null,
    }})
}

/// The fault of one route, as its expected 400 body.
fn expected(route: &str, message: &str) -> Value {
    if route == RESPONSES {
        responses_refused(message)
    } else {
        refused(message)
    }
}

/// Every listed route's answer to one conversation, collected and streamed, is
/// the 400 this fault answers with. The body is read per route, since each spells
/// its content parts its own way.
async fn refuses(server: &TestServer, routes: &[&'static str], build: fn(&str, bool) -> Value, message: &str) {
    for route in routes {
        for stream in [false, true] {
            let body = build(route, stream);
            let (status, answer) = server.post(route, body.clone()).await;
            assert_eq!(400, status, "{route} stream={stream}: {body}");
            assert_eq!(expected(route, message), answer, "{route} stream={stream}: {body}");
        }
    }
}

// 1: the empty source, refused with the video usage.

/// A vision model and a video whose source reads as empty: the 400 is the usage
/// of `video_source` (`serve/engine/image_source.py` 73) in the route's own error
/// shape. `/v1/responses` is answered below: its own translation refuses the
/// source first.
#[tokio::test]
async fn a_video_without_a_source_answers_the_video_usage_message() {
    let server = raised(true).await;
    refuses(&server, &[CHAT, MESSAGES], empty_video_request, VIDEO_USAGE).await;
}

/// The `Responses` shape of the empty source: the route's own translation
/// refuses a `video_url` that is not a non-empty string
/// (`serve/api/responses.py` 98-103), one step before the turn, with its `param`
/// naming the content part and its `code` `unsupported_parameter`.
#[tokio::test]
async fn a_responses_video_without_a_url_is_refused_by_the_translation() {
    let server = raised(true).await;
    for stream in [false, true] {
        let body = body_for(RESPONSES, vec![text(RESPONSES), empty_video(RESPONSES)], vec![], stream);
        let (status, answer) = server.post(RESPONSES, body.clone()).await;
        assert_eq!(
            (
                400,
                json!({"error": {
                    "message": "only videos given as video_url (a data: or http(s) URL) are supported; this server \
                                keeps no files",
                    "type": "invalid_request_error",
                    "param": "input[0].content[1]",
                    "code": "unsupported_parameter",
                }})
            ),
            (status, answer),
            "stream={stream}: {body}"
        );
    }
}

// 2: the model without vision.

/// A model started without `--vision` and a request whose video the encoder
/// could read: the refusal is (a) in the VIDEO words, whatever the route and
/// however the answer goes out (`serve/service.py` 1446-1464).
#[tokio::test]
async fn a_model_without_vision_refuses_every_video() {
    let server = raised(false).await;
    refuses(&server, &ROUTES, video_request, NO_VISION_VIDEOS).await;
}

// 3: the system turn's and the tool result's video.

/// A vision model and a video in the system turn: the refusal is the per-item
/// system fault (`serve/service.py` 1446-1464). Each route carries its system turn
/// own way: `messages[0]` on chat, the `system` field on Messages
/// (`serve/frontend.py` 778-781), `instructions` on Responses
/// (`serve/api/responses.py` 161-164).
#[tokio::test]
async fn a_video_in_a_system_message_is_refused() {
    let server = raised(true).await;
    refuses(&server, &ROUTES, system_video_request, SYSTEM_VIDEO).await;
}

/// The same request with its video in a tool result instead: the per-item tool
/// fault (`serve/service.py` 1446-1464). The tool turn of each route: a `tool` role
/// message on chat, a `tool_result` block on Messages, a `function_call_output`
/// item on Responses.
#[tokio::test]
async fn a_video_in_a_tool_result_is_refused() {
    let server = raised(true).await;
    refuses(&server, &ROUTES, tool_video_request, TOOL_VIDEO).await;
}

// 4: the raw options, refused with Python's repr of the value the client sent.

/// `fps` present and a bool, no number, or outside `0 < fps <= 60`
/// (`serve/service.py` 1446-1464): the refusal repeats the raw value's Python
/// `repr` byte-exact - a string single-quoted, a bool `True`/`False`, a whole
/// number its digits, a list and a dict Python's container spellings, `None` for
/// a JSON null inside one, a float's `repr` - on every route that maps the video.
#[tokio::test]
async fn fps_is_refused_with_pythons_repr_of_the_raw_value() {
    let server = raised(true).await;
    for (raw, shown) in [
        (json!("2"), "'2'"),
        (json!("it's"), "\"it's\""),
        (json!(""), "''"),
        (json!(0), "0"),
        (json!(-1), "-1"),
        (json!(61), "61"),
        (json!(60.5), "60.5"),
        (json!(true), "True"),
        (json!(false), "False"),
        (json!([1]), "[1]"),
        (json!({"a": 1}), "{'a': 1}"),
        (
            json!({"a": [true, null, "x"], "b": 2.5}),
            "{'a': [True, None, 'x'], 'b': 2.5}",
        ),
        (json!([[{"k": []}]]), "[[{'k': []}]]"),
    ] {
        for route in ROUTES {
            let parts = vec![text(route), video_opt(route, "fps", raw.clone())];
            let body = body_for(route, parts, vec![], false);
            let (status, answer) = server.post(route, body.clone()).await;
            let message = format!("{FPS_FAULT}{shown}");
            assert_eq!(
                (400, expected(route, &message)),
                (status, answer),
                "{route}: fps {raw}: {body}"
            );
        }
    }
}

/// `max_frames` present and a bool, no whole number, or outside `4..=768`
/// (`serve/service.py` 1446-1464), the repr rule the same: a float 8.5 is no
/// whole number, `10**18` and a large u64 repeat as their digits, and a float the
/// client spelled whole is still a float's repr.
#[tokio::test]
async fn max_frames_is_refused_with_pythons_repr_of_the_raw_value() {
    let server = raised(true).await;
    for (raw, shown) in [
        (json!(3), "3"),
        (json!(-2), "-2"),
        (json!(769), "769"),
        (json!(8.5), "8.5"),
        (json!(8.0), "8.0"),
        (json!("8"), "'8'"),
        (json!(true), "True"),
        (json!(false), "False"),
        (json!([8]), "[8]"),
        (json!({}), "{}"),
        (json!(1_000_000_000_000_000_000i64), "1000000000000000000"),
        (json!(18_446_744_073_709_551_615u64), "18446744073709551615"),
    ] {
        for route in ROUTES {
            let parts = vec![text(route), video_opt(route, "max_frames", raw.clone())];
            let body = body_for(route, parts, vec![], false);
            let (status, answer) = server.post(route, body.clone()).await;
            let message = format!("{FRAMES_FAULT}{shown}");
            assert_eq!(
                (400, expected(route, &message)),
                (status, answer),
                "{route}: max_frames {raw}: {body}"
            );
        }
    }
}

/// The options that stand: `fps` above 0 and at most 60 as an int or a float,
/// `max_frames` a whole number from 4 to 768, and a JSON null - which the mapper
/// already turned into absent, so the check never sees it and Python's
/// `if fps is not None` never fires (`serve/service.py` 1446-1464). None of
/// these is refused; the engine answers.
#[tokio::test]
async fn a_valid_fps_and_max_frames_reach_the_engine() {
    let server = raised(true).await;
    for (key, raw) in [
        ("fps", json!(2.5)),
        ("fps", json!(2.0)),
        ("fps", json!(0.5)),
        ("fps", json!(60)),
        ("fps", json!(null)),
        ("max_frames", json!(4)),
        ("max_frames", json!(768)),
        ("max_frames", json!(400)),
        ("max_frames", json!(null)),
    ] {
        for route in ROUTES {
            let parts = vec![text(route), video_opt(route, key, raw.clone())];
            for stream in [false, true] {
                let body = body_for(route, parts.clone(), vec![], stream);
                let (status, answer) = server.post(route, body.clone()).await;
                assert_eq!(
                    200, status,
                    "{route} stream={stream}: a valid {key} {raw} was refused: {body} -> {answer}"
                );
            }
        }
    }
}

// 5: the order inside the check.

/// The image faults run before the video faults, and the per-item checks run in
/// their own order (`serve/service.py` 1515-1522, 1446-1464):
///
/// * a request without vision holding an image AND a video answers the IMAGE
///   no-vision words (`... cannot read images`), not the video's;
/// * a request with vision holding an empty image source AND a system-turn video
///   answers the IMAGE usage, not the system video;
/// * a Responses request holding a readable video FIRST and a system-turn image
///   answers the image's system fault, not the video's.
#[tokio::test]
async fn the_image_faults_answer_before_the_video_faults() {
    let blind = raised(false).await;
    refuses(&blind, &ROUTES, image_and_video_request, NO_VISION).await;
    let seeing = raised(true).await;
    refuses(
        &seeing,
        &[CHAT, MESSAGES],
        empty_image_and_system_video_request,
        IMAGE_USAGE,
    )
    .await;
    refuses(&seeing, &[RESPONSES], video_and_system_image_request, SYSTEM_IMAGE).await;
}

/// The per-item order (`serve/service.py` 1446-1464): a system-turn video that
/// also asks for `fps: 0` answers the turn's role, not the option - the role
/// lines come before the option lines for the same item.
#[tokio::test]
async fn the_system_turn_fault_wins_the_option_fault_of_the_same_part() {
    let server = raised(true).await;
    refuses(&server, &ROUTES, system_video_bad_fps_request, SYSTEM_VIDEO).await;
}

// 6: the model whose facts the server does not have.

/// A server that holds no fact for its model - `ServerConfig`'s default, which is
/// every production server until LC5b and PK2 fill the facts: (a) needs a vision
/// KNOWN off, (b) and (d) have no fact in `Facts` to be known at all, so a valid
/// video is not refused for vision, for a model that reads no video, or for the
/// server's video state - it reaches the engine, which answers 200. The per-item
/// faults do not ask the server for a fact and still refuse: the system turn, the
/// tool result and a bad `fps`.
#[tokio::test]
async fn unknown_facts_do_not_refuse_a_video_for_vision_or_state() {
    let server = raised_without_facts().await;
    for route in ROUTES {
        for stream in [false, true] {
            let body = video_request(route, stream);
            let (status, answer) = server.post(route, body.clone()).await;
            assert_eq!(
                200, status,
                "{route} stream={stream}: a video of a model with unknown facts was refused: {body} -> {answer}"
            );
        }
    }
    refuses(&server, &ROUTES, system_video_request, SYSTEM_VIDEO).await;
    refuses(&server, &ROUTES, tool_video_request, TOOL_VIDEO).await;
    let message = format!("{FPS_FAULT}True");
    let server = raised_without_facts().await;
    refuses(
        &server,
        &ROUTES,
        |route, stream| {
            body_for(
                route,
                vec![text(route), video_opt(route, "fps", json!(true))],
                vec![],
                stream,
            )
        },
        &message,
    )
    .await;
}

/// ENGINE-FACTS P3's regression guard, the video half: a model whose static facts
/// EXIST but hold no vision record - the generic adapter's shape since the P3
/// fill - is not refused for vision: `EngineFacts::vision` stays `None`, the
/// check skips, and a valid video reaches the engine, which answers 200. The fill
/// must not turn "no record" into a known-off `Some(false)`, which would newly
/// refuse a video request the engine could have taken.
#[tokio::test]
async fn static_facts_without_a_vision_record_do_not_refuse_a_video() {
    let server = raised_with_facts_without_vision().await;
    for route in ROUTES {
        for stream in [false, true] {
            let body = video_request(route, stream);
            let (status, answer) = server.post(route, body.clone()).await;
            assert_eq!(
                200, status,
                "{route} stream={stream}: a video of a model whose facts hold no vision record was refused: {body} -> {answer}"
            );
        }
    }
}

// 7: the after-beat frame.

/// The route's after-beat frame, byte for byte, from `_stream_error`
/// (`serve/handler.py` 418-430): chat's `data: {"error": ...}` and its `[DONE]`,
/// Messages' bare `{"type": "error", "error": ...}`, Responses' bare
/// `{"type": "error", "code": ..., "message": ...}` with a null `code`.
fn after_beat_frame(route: &str, message: &str) -> String {
    let words = serde_json::to_string(message).expect("the message is a JSON string");
    match route {
        MESSAGES => format!(
            "event: error\ndata: {{\"type\": \"error\", \"error\": {{\"type\": \"invalid_request_error\", \"message\": \
             {words}}}}}\n\n"
        ),
        RESPONSES => format!("event: error\ndata: {{\"type\": \"error\", \"code\": null, \"message\": {words}}}\n\n"),
        _ => format!(
            "data: {{\"error\": {{\"type\": \"invalid_request_error\", \"message\": {words}}}}}\n\ndata: [DONE]\n\n"
        ),
    }
}

/// A stream whose grant arrives after its queue beat - the model still loading
/// when the beat commits the headers, the load released a moment later - and
/// whose own fault is a video: there is no status code left to answer with, so
/// the refusal rides the route's after-beat frame. One case per route: the empty
/// source on the `OpenAI`-shaped two, the known no-vision on Responses (its
/// translation reads the source there fine).
#[tokio::test]
async fn a_video_refusal_after_the_beat_rides_the_after_beat_frame() {
    for (route, vision, build, message) in [
        (CHAT, true, empty_video_request as fn(&str, bool) -> Value, VIDEO_USAGE),
        (MESSAGES, true, empty_video_request, VIDEO_USAGE),
        (RESPONSES, false, video_request, NO_VISION_VIDEOS),
    ] {
        let gate = Gate::new();
        let server = gated(&gate, vision, Duration::from_millis(20), Duration::from_secs(10)).await;
        let release = Arc::clone(&gate);
        let opener = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(300)).await;
            release.release();
        });
        let body = build(route, true);
        let req = server.build_post(route, body.to_string().into_bytes(), &[]);
        let response = server.response(req).await;
        assert_eq!(200, response.status().as_u16(), "{route}: the beat commits the headers");
        let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
        let raw = String::from_utf8_lossy(&bytes).into_owned();
        assert!(raw.starts_with(BEAT), "{route}: the beat opens the body: {raw}");
        let frame = after_beat_frame(route, message);
        let beats = raw
            .strip_suffix(&frame)
            .unwrap_or_else(|| panic!("{route}: the refusal is the route's own after-beat frame: {raw}"));
        assert!(
            beats.replace(BEAT, "").is_empty(),
            "{route}: the body is the beat's comments and one frame: {raw}"
        );
        opener.await.expect("the gate opens");
    }
}

// 8: MV1b slice 1 - the video facts the start-up wiring fills.

/// A model whose dialect reads no video (`reads_video` `Some(false)`, the fill
/// of a `DialectSpec` whose `video_pad` is `""` - DeepSeek41's, the port of
/// `serve/service.py` 1451-1452's `not self.dialect.video_pad`): every video is
/// refused with the model's own words, on every route, collected and streamed -
/// and the vision fault still answers first, as the check's order has it.
#[tokio::test]
async fn a_model_that_reads_no_video_refuses_every_video() {
    let (server, _sender) = raised_with_video_facts(true, Some(false), None).await;
    refuses(&server, &ROUTES, video_request, NO_VIDEO).await;
    // The vision fault wins over it (serve/service.py 1449-1452: the vision
    // check runs first).
    let (blind, _sender) = raised_with_video_facts(false, Some(false), None).await;
    refuses(&blind, &ROUTES, video_request, NO_VISION_VIDEOS).await;
}

/// A model whose dialect reads video (`reads_video` `Some(true)`, the Qwen
/// family's `<|video_pad|>`) and a video the encoder can read: the fact passes
/// and the video reaches the engine, which answers 200.
#[tokio::test]
async fn a_model_that_reads_video_lets_it_reach_the_engine() {
    let (server, _sender) = raised_with_video_facts(true, Some(true), None).await;
    for route in ROUTES {
        for stream in [false, true] {
            let body = video_request(route, stream);
            let (status, answer) = server.post(route, body.clone()).await;
            assert_eq!(
                200, status,
                "{route} stream={stream}: a video of a model that reads video was refused: {body} -> {answer}"
            );
        }
    }
}

/// The encoder's `VIDEO off <reason>` line (`_video_state_check`,
/// `serve/service.py` 1466-1470): the refusal is the server's words over the
/// encoder's own reason, on every route, collected and streamed.
#[tokio::test]
async fn the_encoders_off_line_refuses_with_its_own_reason() {
    let (server, _sender) =
        raised_with_video_facts(true, Some(true), Some(Some("off FFmpeg not found".to_string()))).await;
    refuses(
        &server,
        &ROUTES,
        video_request,
        &format!("{VIDEO_STATE}FFmpeg not found"),
    )
    .await;
}

/// The engine that has not said (`VIDEO ` line never read - the watch stands,
/// the value `None`): Python reads the silence as `off its encoder has not said
/// whether it reads video` and refuses with it (`serve/service.py` 1467).
#[tokio::test]
async fn an_unspoken_video_state_refuses_with_its_own_words() {
    let (server, _sender) = raised_with_video_facts(true, Some(true), Some(None)).await;
    refuses(
        &server,
        &ROUTES,
        video_request,
        &format!("{VIDEO_STATE}its encoder has not said whether it reads video"),
    )
    .await;
}

/// The encoder's `VIDEO on <why>` line (`video_on`, `serve/service.py` 1439-1444;
/// `_video_state_check`'s `startswith("on")`): the state reads and a valid video
/// reaches the engine, which answers 200.
#[tokio::test]
async fn the_encoders_on_line_lets_the_video_reach_the_engine() {
    let (server, _sender) = raised_with_video_facts(true, Some(true), Some(Some("on FFmpeg 8".to_string()))).await;
    for route in ROUTES {
        for stream in [false, true] {
            let body = video_request(route, stream);
            let (status, answer) = server.post(route, body.clone()).await;
            assert_eq!(
                200, status,
                "{route} stream={stream}: a video of an encoder that reads was refused: {body} -> {answer}"
            );
        }
    }
}

/// The per-item faults still refuse before the video-state fault: the state check
/// runs after the items (`serve/service.py` 1515-1522, 1543-1544 - `_encode_media`
/// runs it for a video it is encoding), so a system turn's video answers the
/// system fault even on a server whose encoder reads none.
#[tokio::test]
async fn the_per_item_faults_answer_before_the_video_state() {
    let (server, _sender) = raised_with_video_facts(true, Some(true), Some(Some("off none".to_string()))).await;
    refuses(&server, &ROUTES, system_video_request, SYSTEM_VIDEO).await;
    refuses(&server, &ROUTES, tool_video_request, TOOL_VIDEO).await;
}
