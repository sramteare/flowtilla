//! MV1a step 3: the three image faults of `_check_images`, refused at the
//! generation's start on all three generation routes.
//!
//! Python refuses them in `Service._check_images` (basalt @ 0db0a4faa
//! `serve/service.py` 1506-1513), which `_prepare` 1515-1521 calls only for a
//! conversation that holds an image, and every refusal goes out as a `ValueError`
//! from `_refuse_images` 2725-2728. The three, in order:
//!
//! * (a) the model has no vision: `this server was started without image input
//!   (--vision), so it cannot read images`;
//! * (b) a system message holds an image: `a system prompt cannot hold an image`;
//! * (c) an image source reads as empty: `image_source.USAGE`
//!   (`serve/engine/image_source.py` 34).
//!
//! (a) fires only on a KNOWN `vision == false`: while nothing fills
//! `ServerConfig::engine_facts` for every model (until LC5b and PK2), the server
//! holds no fact, and an image is not refused for vision - it reaches the engine,
//! which is what the last section shows on the default config.
//!
//! WHERE it runs is part of the rule: `_prepare` comes after `_take_turn` and
//! `svc.load()` (`serve/handler.py` 1106-1110 chat, 1607-1611 Messages,
//! 1294-1302 Responses), so the router's refusals answer first - one test holds
//! the model's single slot with another request for it - and an image refusal of
//! a stream that waited past its queue beat rides the route's after-beat error
//! frame (`serve/handler.py` 418-430). The Responses route's own translation
//! refuses an empty `image_url` one step earlier
//! (`serve/api/responses.py` 84-91), so its (c) is answered before the turn
//! there; both that answer and the route's shape for (a) and (b) are pinned.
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
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::facts::{EngineFacts, Facts};
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

/// The model every request names: one alias, one replica, one slot.
const MODEL: &str = "vis";

/// `_check_images`' first refusal (`serve/service.py` 1507-1508).
const NO_VISION: &str = "this server was started without image input (--vision), so it cannot read images";

/// `_check_images`' second refusal (`serve/service.py` 1509-1510).
const SYSTEM_IMAGE: &str = "a system prompt cannot hold an image";

/// `image_source.USAGE` (`serve/engine/image_source.py` 34), the third refusal.
const USAGE: &str = "an image must be a data: URL, an http(s) URL or a local file path";

/// A source the encoder can read, so a test of (a) or (b) asks only about that.
const DATA: &str = "data:image/png;base64,iVBORw0KGgo=";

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

// The engines and the servers.

/// A one-model engine. The vision the check reads is not the engine's capability
/// but the server's own record of Python's `svc.vision is not None`
/// (`serve/service.py` 1507) - `Facts::vision`, which `routes::turn` reads
/// through `ServerConfig::engine_facts` - so the flag is set with the config.
fn backend() -> Arc<FakeBackend> {
    Arc::new(FakeBackend::builder(MODEL).build())
}

/// The config's half of a model with image input on: the facts every model
/// answers with.
fn facts(vision: bool) -> EngineFacts {
    EngineFacts::from_fn(move |_| {
        Some(Facts {
            vision: Some(vision),
            ..Facts::default()
        })
    })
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
/// and PK2 fill the vision for every model.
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
/// the engine answers on its own). The facts answer the routes (the engine names
/// no vision record of its own); the media check holds no record to gate on.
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

// The request bodies. Every route takes the same conversation: a user turn of
// `parts`, optionally a system turn before it, streamed or collected.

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

/// An image part whose source reads as empty: the `OpenAI` route's `image_url` is
/// a number, which both the Python's `_image_source` (`serve/frontend.py`
/// 169-179) and its port hand on as `""`.
fn empty_image(route: &str) -> Value {
    match route {
        MESSAGES => json!({"type": "image", "source": {"type": "url", "url": ""}}),
        RESPONSES => json!({"type": "input_image", "image_url": ""}),
        _ => json!({"type": "image_url", "image_url": 5}),
    }
}

/// A user turn of one text part.
fn user_text(route: &str) -> Vec<Value> {
    vec![text(route)]
}

/// A user turn of a text part and an image the encoder can read.
fn user_image(route: &str) -> Vec<Value> {
    vec![text(route), image(route)]
}

/// A user turn of a text part and an image whose source reads as empty.
fn user_empty_image(route: &str) -> Vec<Value> {
    vec![text(route), empty_image(route)]
}

/// A system turn of a text part and an image the encoder can read.
fn system_image(route: &str) -> Vec<Value> {
    vec![text(route), image(route)]
}

/// No system turn at all.
fn no_system(_route: &str) -> Vec<Value> {
    Vec::new()
}

// The answers.

/// The 400 chat and Messages answer an image fault with, the `OpenAI` two-key
/// body of `serve/handler.py` 863-867 (for Messages it is the route's own `Start`
/// cell of the same lines, over `serve/prompt.py` 136-162).
fn refused(message: &str) -> Value {
    json!({"error": {"type": "invalid_request_error", "message": message}})
}

/// The 400 `/v1/responses` answers a start fault of the prompt with: the
/// `ValueError` re-thrown as `ResponsesError(str(e), "input", ...)`
/// (`serve/handler.py` 1300-1302) - `param` "input" and `code` null while the
/// words name no context overflow.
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
/// the 400 this fault answers with. The parts are read per route, since each
/// spells its content parts its own way.
async fn refuses(
    server: &TestServer,
    routes: &[&'static str],
    user: fn(&str) -> Vec<Value>,
    system: fn(&str) -> Vec<Value>,
    message: &str,
) {
    for route in routes {
        for stream in [false, true] {
            let body = body_for(route, user(route), system(route), stream);
            let (status, answer) = server.post(route, body.clone()).await;
            assert_eq!(400, status, "{route} stream={stream}: {body}");
            assert_eq!(expected(route, message), answer, "{route} stream={stream}: {body}");
        }
    }
}

// 1: the empty source, refused with `image_source.USAGE`.

/// A vision model and an image whose source reads as empty: the 400 is
/// `image_source.USAGE` (`serve/engine/image_source.py` 34) in the route's own
/// error shape - the `OpenAI` two-key body of `serve/handler.py` 863-867 on chat,
/// and the same arm on Messages (`serve/prompt.py` 136-162 re-raises a start
/// fault before the headers). `/v1/responses` is answered below: its own
/// translation refuses the source first.
#[tokio::test]
async fn an_empty_image_source_answers_pythons_usage_message() {
    let server = raised(true).await;
    refuses(&server, &[CHAT, MESSAGES], user_empty_image, no_system, USAGE).await;
}

/// The `Responses` shape of a start fault of the prompt: the `ValueError`
/// re-thrown as `ResponsesError(str(e), "input", code)` (`serve/handler.py`
/// 1300-1302) - `param` "input", `code` null while the words name no context
/// overflow - answered with (a), the fault that route can be shown with an image
/// whose source reads fine.
#[tokio::test]
async fn a_responses_start_fault_answers_the_responses_error_shape() {
    let blind = raised(false).await;
    refuses(&blind, &[RESPONSES], user_image, no_system, NO_VISION).await;
}

/// The refusal that stands in front of `_check_images`' (c) on `/v1/responses`:
/// the route's own translation refuses an `image_url` that is not a non-empty
/// string (`serve/api/responses.py` 84-91), so the fault is answered one step
/// earlier there, with the Python's own words, its `param` naming the content
/// part and its `code` `unsupported_parameter`.
#[tokio::test]
async fn a_responses_image_without_a_url_is_refused_by_the_translation() {
    let server = raised(true).await;
    for stream in [false, true] {
        let body = body_for(RESPONSES, vec![text(RESPONSES), empty_image(RESPONSES)], vec![], stream);
        let (status, answer) = server.post(RESPONSES, body.clone()).await;
        assert_eq!(
            (
                400,
                json!({"error": {
                    "message": "only images given as image_url (a data: or http(s) URL) are supported; this server \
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

/// A model started without `--vision` and a request whose image the encoder could
/// read: the refusal is (a), whatever the route and however the answer goes out
/// (`serve/service.py` 1507-1508).
#[tokio::test]
async fn a_model_without_vision_refuses_every_image() {
    let server = raised(false).await;
    refuses(&server, &ROUTES, user_image, no_system, NO_VISION).await;
}

// 3: the system message's image.

/// A vision model and an image in the system turn: the refusal is (b), the
/// template rendering no media into a system turn (`serve/service.py`
/// 1509-1510). Each route carries its system turn its own way: `messages[0]` on
/// chat, the `system` field on Messages (`serve/frontend.py` 778-781),
/// `instructions` on Responses (`serve/api/responses.py` 161-164).
#[tokio::test]
async fn an_image_in_a_system_message_is_refused() {
    let server = raised(true).await;
    refuses(&server, &ROUTES, user_text, system_image, SYSTEM_IMAGE).await;
}

// 4: the order inside the check.

/// The faults together answer in `_check_images`' order, top line first
/// (`serve/service.py` 1507-1512): without vision the model's own fault wins over
/// the system image and the empty source - (a) over (b) and (c) - and with vision
/// the system image wins over the empty source - (b) over (c).
///
/// `/v1/responses` is shown the pairs it can be shown: its translation answers an
/// empty source first (see
/// [`a_responses_image_without_a_url_is_refused_by_the_translation`]), so on that
/// route the second half of the pair is (b) over a source that reads.
#[tokio::test]
async fn the_image_faults_answer_in_pythons_order() {
    let blind = raised(false).await;
    refuses(&blind, &[CHAT, MESSAGES], user_empty_image, system_image, NO_VISION).await;
    refuses(&blind, &[RESPONSES], user_image, system_image, NO_VISION).await;
    let seeing = raised(true).await;
    refuses(&seeing, &[CHAT, MESSAGES], user_empty_image, system_image, SYSTEM_IMAGE).await;
    refuses(&seeing, &[RESPONSES], user_text, system_image, SYSTEM_IMAGE).await;
}

// 5: the router first.

/// The two-fault order against the router: a request whose model is held - its
/// load still running, so the request waits for its turn - is refused by the
/// router and its image fault is never reached, because `_check_images` runs
/// inside `prepare` and `_take_turn` comes first
/// (`serve/handler.py` 1106-1110, 1294-1302, 1607-1611). Once the model is up the
/// same request reaches the check and answers (a) on this `vision=false` server.
///
/// The router's refusal of a request that cannot be granted within the wait bound
/// is the 503 `server_error`: a request is never the 409 `model_busy`, which is
/// the model controls' refusal (`serve/handler.py` 684-697 for `/v1/load` and
/// `/v1/unload`, `docs/design-rules-scheduling.md`: "`/load` and requests are
/// 503"). What this pins is that the ROUTER's answer goes out, not the image 400.
#[tokio::test]
async fn a_busy_model_is_refused_before_the_image_check() {
    for route in ROUTES {
        for stream in [false, true] {
            let gate = Gate::new();
            // The beat far longer than the wait for a grant: nothing here is
            // answered after a beat (that half is the next test), the point is the
            // order.
            let server = gated(&gate, false, Duration::from_secs(30), Duration::from_millis(300)).await;
            let body = body_for(route, user_image(route), no_system(route), stream);
            let (status, answer) = server.post(route, body.clone()).await;
            assert_ne!(
                400, status,
                "{route} stream={stream}: the image check ran before the router: {answer}"
            );
            assert_eq!(
                503, status,
                "{route} stream={stream}: the router's refusal answers first: {body} -> {answer}"
            );
            assert_eq!(
                "server_error",
                answer["error"]["type"].as_str().unwrap_or_default(),
                "{route} stream={stream}: {answer}"
            );
            assert!(
                answer["error"]["message"]
                    .as_str()
                    .is_some_and(|message| !message.contains("image")),
                "{route}: the image words are not the router's: {answer}"
            );
            // The model is up: the very same request now reaches `prepare` and
            // answers (a) on this `vision=false` server.
            gate.release();
            let (status, answer) = retry_until(&server, route, body.clone(), 400).await;
            assert_eq!(
                (400, expected(route, NO_VISION)),
                (status, answer),
                "{route} stream={stream}: after the load: {body}"
            );
        }
    }
}

/// Post `body` on `route` until the answer is no longer the bounded wait, bounded
/// by the load the release started: the answer, whatever it turned out to be.
async fn retry_until(server: &TestServer, route: &str, body: Value, wanted: u16) -> (u16, Value) {
    let mut answer = Value::Null;
    for _ in 0..200 {
        let (status, reply) = server.post(route, body.clone()).await;
        if status != 503 {
            return (status, reply);
        }
        assert_ne!(wanted, 503, "a test that wants the 503 must not retry");
        answer = reply;
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    (503, answer)
}

// 6: no image at all.

/// A request with no image is untouched by the check, on a `--vision` model and
/// on one started without it: `_prepare` calls `_check_images` only `if images:`
/// (`serve/service.py` 1519), so a text request never hears the vision refusal.
/// The goldens answer for the bytes of the 200; what is pinned here is that it
/// still stands on all three routes, collected and streamed.
#[tokio::test]
async fn a_request_without_an_image_answers_as_before() {
    for vision in [true, false] {
        let server = raised(vision).await;
        for route in ROUTES {
            for stream in [false, true] {
                let body = body_for(route, vec![text(route)], vec![], stream);
                let (status, answer) = server.post(route, body.clone()).await;
                assert_eq!(
                    200, status,
                    "{route} stream={stream} vision={vision}: {body} -> {answer}"
                );
            }
        }
    }
}

// 7: the turn comes back.

/// An image refusal hands its turn back: the request was granted, so its turn
/// ends on the refusal exactly once - Python's request `finally` leaves it
/// (`serve/handler.py` 880-887) - and the replica is free again: `/v1/unload`
/// answers instead of staying 409 `model_busy` behind a phantom that never left
/// (`crates/flowtilla-server/tests/chat.rs`'s `a_refused_generation_ends_the_turn`
/// pins the same leak for the engine's own refusal). Every route, collected and
/// streamed, and the refusal of each of the three faults.
#[tokio::test]
async fn an_image_refusal_hands_its_turn_back() {
    for (route, vision, parts, system, message) in [
        (CHAT, true, vec![text(CHAT), empty_image(CHAT)], vec![], USAGE),
        (CHAT, false, vec![text(CHAT), image(CHAT)], vec![], NO_VISION),
        (
            CHAT,
            true,
            vec![text(CHAT)],
            vec![text(CHAT), image(CHAT)],
            SYSTEM_IMAGE,
        ),
        (
            MESSAGES,
            true,
            vec![text(MESSAGES), empty_image(MESSAGES)],
            vec![],
            USAGE,
        ),
        (
            MESSAGES,
            true,
            vec![text(MESSAGES)],
            vec![text(MESSAGES), image(MESSAGES)],
            SYSTEM_IMAGE,
        ),
        (
            RESPONSES,
            false,
            vec![text(RESPONSES), image(RESPONSES)],
            vec![],
            NO_VISION,
        ),
        (
            RESPONSES,
            true,
            vec![text(RESPONSES)],
            vec![text(RESPONSES), image(RESPONSES)],
            SYSTEM_IMAGE,
        ),
    ] {
        for stream in [false, true] {
            let server = raised(vision).await;
            let body = body_for(route, parts.clone(), system.clone(), stream);
            let (status, answer) = server.post(route, body.clone()).await;
            assert_eq!(
                (400, expected(route, message)),
                (status, answer),
                "{route} stream={stream}: {body}"
            );
            // The replica is free again: the refusal ended the turn it was granted.
            let (status, answer) = server
                .post_json("/v1/unload", json!({"model": MODEL}).to_string().into_bytes(), &[])
                .await;
            assert_eq!(
                200, status,
                "{route} stream={stream}: the refusal kept the turn: {answer}"
            );
        }
    }
}

// 8: the after-beat frame.

/// The route's after-beat frame, byte for byte, from `_stream_error`
/// (`serve/handler.py` 418-430): chat's `data: {"error": ...}` and its `[DONE]`,
/// Messages' bare `{"type": "error", "error": ...}`, Responses' bare
/// `{"type": "error", "code": ..., "message": ...}` with the `code` of the body
/// `_json` was given - null for a fault that names no code.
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
/// when the beat commits the headers, the load released a moment later - and whose
/// own fault is an image: there is no status code left to answer with, so the
/// refusal rides the route's after-beat frame, in the bytes `_json` would have sent
/// through `_stream_error` (`serve/handler.py` 435-438 over 418-430).
#[tokio::test]
async fn an_image_refusal_after_the_beat_rides_the_after_beat_frame() {
    for (route, vision, user, message) in [
        (CHAT, true, user_empty_image as fn(&str) -> Vec<Value>, USAGE),
        (MESSAGES, true, user_empty_image, USAGE),
        (RESPONSES, false, user_image, NO_VISION),
    ] {
        let gate = Gate::new();
        let server = gated(&gate, vision, Duration::from_millis(20), Duration::from_secs(10)).await;
        let release = Arc::clone(&gate);
        let opener = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(300)).await;
            release.release();
        });
        let body = body_for(route, user(route), no_system(route), true);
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

/// The other half of the same rule: a refusal that lands inside the beat is
/// answered as an answer, not as a frame - with the default 10 s beat the image
/// 400 goes out whole, with no `: keep-alive` before it.
#[tokio::test]
async fn an_image_refusal_inside_the_beat_answers_the_status() {
    let server = raised(true).await;
    let body = body_for(CHAT, vec![text(CHAT), empty_image(CHAT)], vec![], true);
    let req = server.build_post(CHAT, body.to_string().into_bytes(), &[]);
    let response = server.response(req).await;
    assert_eq!(400, response.status().as_u16(), "no beat, no frame");
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let text = String::from_utf8_lossy(&bytes).into_owned();
    assert!(!text.contains(": keep-alive"), "the headers never went out: {text}");
    assert_eq!(
        refused(USAGE),
        serde_json::from_str::<Value>(&text).expect("a JSON body")
    );
}

// 9: the model whose facts the server does not have.

/// A server that holds no fact for its model - `ServerConfig`'s default, which is
/// every production server until LC5b and PK2 fill the facts: (a) needs a vision
/// that is KNOWN off, so a request whose image the encoder could read is not
/// refused for vision and reaches the engine, which answers 200. The two faults
/// that do not ask the server for a fact still refuse: (c) the empty source on the
/// `OpenAI`-shaped routes (on `/v1/responses` the route's own translation answers
/// it one step earlier) and (b) the image in the system turn, on every route.
#[tokio::test]
async fn unknown_facts_do_not_refuse_an_image_for_vision() {
    let server = raised_without_facts().await;
    for route in ROUTES {
        for stream in [false, true] {
            let body = body_for(route, user_image(route), no_system(route), stream);
            let (status, answer) = server.post(route, body.clone()).await;
            assert_eq!(
                200, status,
                "{route} stream={stream}: an image of a model with unknown facts was refused for vision: {body} -> {answer}"
            );
        }
    }
    refuses(&server, &[CHAT, MESSAGES], user_empty_image, no_system, USAGE).await;
    refuses(&server, &ROUTES, user_text, system_image, SYSTEM_IMAGE).await;
}

/// ENGINE-FACTS P3's regression guard: a model whose static facts EXIST but hold
/// no vision record - the generic adapter's shape since the P3 fill - is not
/// refused for vision: `EngineFacts::vision` stays `None` (the facts answer the
/// routes, and the media check has no record to gate on), the check skips, and the
/// image reaches the engine, which answers 200. Before P3 the production table
/// held no facts at all for such a model and the check skipped the same way; the
/// fill must not turn "no record" into a known-off `Some(false)`, which would
/// newly refuse an image request the engine could have taken.
#[tokio::test]
async fn static_facts_without_a_vision_record_do_not_refuse_an_image() {
    let server = raised_with_facts_without_vision().await;
    for route in ROUTES {
        for stream in [false, true] {
            let body = body_for(route, user_image(route), no_system(route), stream);
            let (status, answer) = server.post(route, body.clone()).await;
            assert_eq!(
                200, status,
                "{route} stream={stream}: an image of a model whose facts hold no vision record was refused for vision: {body} -> {answer}"
            );
        }
    }
}
