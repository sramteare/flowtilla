//! MV1b slice 7: the media/vision status wiring's parity with the Python -
//! `/v1/models`' `architecture` and `asleep` (`serve/service.py` 114-124
//! `model_entry`), `/v1/status`' `vision` block (`serve/service.py` 1327),
//! `/props`' `modalities` read LIVE through the port of `Service.video_on()`
//! (`serve/service.py` 1439-1445, `serve/handler.py` 969) - over the three
//! shapes the live config serves: a dynamic video model (the
//! qwen3.8-flash-next-vision shape: vision on, the dialect reads video, the
//! engine's `VIDEO ` line `on...`), a dynamic image-only model (the
//! DeepSeek-V4.1-Flash-1214 shape: vision on, the dialect reads no video), and
//! a vision-off model (the qwen3.8 shape). Plus the media success path: an
//! image and a video request of a model whose vision is KNOWN on answer 200 on
//! every generation route - the check passes and the request reaches the
//! engine - where the refusals (`mv1a_media.rs`, `mv1a_media_video.rs`) and the
//! engine's own media path (`basalt_mv1b_media.rs`) are pinned elsewhere.
//!
//! Requests run in-process through axum's tower `oneshot` (reqwest is banned
//! here), as the other route tests do.
//!
//! The success path's honesty: the fake engine answers whatever it is asked,
//! so a 200 here proves the server's half - the media check passed and the
//! request arrived at the engine whole (the receipt test reads the media part
//! back off `last_request()`) - not that a real encoder read the source. That
//! is the real-GPU window's half (`docs/cutover/mv1b-vision-check.md`).

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::sync::Arc;

use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::generate::{ContentPart, Prompt};
use flowtilla_router::api::{ModelId, ReplicaBackend, ReplicaId};
use flowtilla_server::facts::{EngineFacts, Facts};
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

/// The model every request names: one alias, one replica, one slot.
const MODEL: &str = "vis7";

/// The first model's id: the core hands ids out from 1.
const MODEL_ID: ModelId = ModelId(1);

/// The first model's replica: `TestServer` books one replica per model from 1.
const REPLICA: ReplicaId = ReplicaId(1);

/// A source the encoder can read, so a success test asks only about the check.
const DATA: &str = "data:image/png;base64,iVBORw0KGgo=";

/// A video source the encoder can read.
const VDATA: &str = "data:video/mp4;base64,AAAA";

/// The three generation routes.
const ROUTES: [&str; 3] = ["/v1/chat/completions", "/v1/messages", "/v1/responses"];

// The engines, the facts and the servers.

/// A one-model engine. `can_sleep` is on so the `/sleep` test's engine op
/// completes (the default fake answers `Unsupported` and the core reverts the
/// replica); no other test sleeps, so the flag changes nothing else.
fn backend() -> Arc<FakeBackend> {
    Arc::new(FakeBackend::builder(MODEL).can_sleep(true).build())
}

/// The facts table of one model shape, filled the way the start-up wiring
/// fills it (`main.rs`'s `checked_books`): the static facts (Basalt, the
/// vision record), the vision map's entry, the reads-video map's entry, the
/// model's replica, and the replica's `VIDEO ` watch carrying `line` (`None`:
/// the watch stands but the engine has not said; `state: None` skips the watch
/// entirely - the generic adapter's shape). The sender rides out so the watch
/// stays live for the test's requests.
// The double Option is the record's own shape: `None` for no watch, `Some(None)`
// for a watch the engine has not filled, `Some(Some(text))` for the line as it
// read (the same shape `EngineFacts::video_state` answers).
#[allow(clippy::option_option, reason = "the record's own shape: no watch, unspoken, said")]
fn wired_facts(
    vision: Option<bool>,
    reads_video: Option<bool>,
    line: Option<Option<String>>,
) -> (EngineFacts, Option<tokio::sync::watch::Sender<Option<String>>>) {
    let mut reads = std::collections::BTreeMap::new();
    if let Some(reads_video) = reads_video {
        reads.insert(MODEL_ID, reads_video);
    }
    let mut video = std::collections::BTreeMap::new();
    let mut sender = None;
    if let Some(line) = line {
        let (tx, rx) = tokio::sync::watch::channel(line);
        video.insert(REPLICA, rx);
        sender = Some(tx);
    }
    let mut replicas = std::collections::BTreeMap::new();
    if vision.is_some() {
        // The start-up wiring books a replica per Basalt model; the vision map's
        // entry is the mark of one.
        replicas.insert(MODEL_ID, REPLICA);
    }
    let facts = EngineFacts::from_fn(move |_| {
        Some(Facts {
            engine: "basalt".to_string(),
            vision,
            video: if vision == Some(false) { Some(false) } else { None },
            ..Facts::default()
        })
    })
    .with_vision(
        vision
            .map(|vision| std::collections::BTreeMap::from([(MODEL_ID, vision)]))
            .unwrap_or_default(),
    )
    .with_reads_video(reads)
    .with_video(video)
    .with_replicas(replicas);
    (facts, sender)
}

/// A raised server of one model with its facts table as given, and the fake
/// engine whose `last_request()` the receipt tests read back.
#[allow(clippy::option_option, reason = "the record's own shape: no watch, unspoken, said")]
async fn raised_with(
    vision: Option<bool>,
    reads_video: Option<bool>,
    line: Option<Option<String>>,
) -> (
    TestServer,
    Option<tokio::sync::watch::Sender<Option<String>>>,
    Arc<FakeBackend>,
) {
    let engine = backend();
    let (facts, sender) = wired_facts(vision, reads_video, line);
    let server = TestServer::start_with(
        &[MODEL],
        vec![Arc::clone(&engine) as Arc<dyn ReplicaBackend>],
        move |cfg| {
            cfg.engine_facts = facts;
        },
    )
    .await
    .expect("server");
    server.raise().await.expect("the engine starts");
    (server, sender, engine)
}

// The route bodies: the three shapes' own spellings, as `mv1a_media.rs` spells
// them.

/// A chat body of one user turn of parts.
fn chat_body(parts: Vec<Value>) -> Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": Value::Array(parts)}]})
}

/// A Messages body of one user turn of parts.
fn messages_body(parts: Vec<Value>) -> Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": Value::Array(parts)}]})
}

/// A Responses body of one user turn of parts.
fn responses_body(parts: Vec<Value>) -> Value {
    json!({"model": MODEL, "input": [{"type": "message", "role": "user", "content": Value::Array(parts)}]})
}

/// One route's body for one conversation.
fn body_for(route: &str, parts: Vec<Value>) -> Value {
    match route {
        "/v1/messages" => messages_body(parts),
        "/v1/responses" => responses_body(parts),
        _ => chat_body(parts),
    }
}

/// A text part in the route's own spelling.
fn text(route: &str) -> Value {
    let kind = if route == "/v1/responses" { "input_text" } else { "text" };
    json!({"type": kind, "text": "hi"})
}

/// An image part with a source the encoder can read.
fn image(route: &str) -> Value {
    match route {
        "/v1/messages" => json!({"type": "image", "source": {"type": "url", "url": DATA}}),
        "/v1/responses" => json!({"type": "input_image", "image_url": DATA}),
        _ => json!({"type": "image_url", "image_url": DATA}),
    }
}

/// A video part with a source the encoder can read.
fn video(route: &str) -> Value {
    match route {
        "/v1/messages" => json!({"type": "video", "source": {"type": "url", "url": VDATA}}),
        "/v1/responses" => json!({"type": "input_video", "video_url": VDATA}),
        _ => json!({"type": "video_url", "video_url": VDATA}),
    }
}

// The status wiring's parity over the three live-config shapes.

/// The dynamic VIDEO model (the qwen3.8-flash-next-vision shape): vision on,
/// the dialect reads video, the engine's `VIDEO ` line `on...`. `/v1/models`
/// lists `["text", "image", "video"]` with `asleep` false (Python
/// `serve/service.py` 119, 122-124), `/v1/status` answers the vision block
/// (1327), and `/props` answers the LIVE `video_on` - `modalities.video` true
/// and `video` the fifth capability (`serve/handler.py` 969, 978-980).
#[tokio::test]
async fn the_dynamic_video_model_lists_image_and_video_modalities() {
    let (server, _tx, _engine) = raised_with(Some(true), Some(true), Some(Some("on FFmpeg 8".to_string()))).await;

    let (status, body) = server.get_json("/v1/models").await;
    assert_eq!(status, 200, "{body}");
    let row = &body["data"][0];
    assert_eq!(row["id"], json!(MODEL), "{body}");
    assert_eq!(
        row["architecture"]["input_modalities"],
        json!(["text", "image", "video"]),
        "the vision is on and video_on says the engine reads video (service.py 122-123): {body}"
    );
    assert_eq!(
        row["architecture"]["output_modalities"],
        json!(["text"]),
        "service.py 124: {body}"
    );
    assert_eq!(row["asleep"], json!(false), "service.py 119: {body}");

    let (status, body) = server.get_json("/v1/status").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["vision"],
        json!({"enabled": true, "available": true, "error": null}),
        "service.py 1311, 1327: {body}"
    );

    let (status, body) = server.get_json("/props").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["modalities"],
        json!({"vision": true, "video": true}),
        "handler.py 969 reads svc.video_on() live: {body}"
    );
    assert_eq!(
        body["basalt"]["capabilities"],
        json!(["answer_now", "logprobs", "documents", "video"]),
        "handler.py 978-980: {body}"
    );
}

/// The dynamic IMAGE-ONLY model (the DeepSeek-V4.1-Flash-1214 shape): vision
/// on, the dialect reads no video (`video_pad` empty). `/v1/models` lists
/// `["text", "image"]` - Python's `video_on` false by its second rule
/// (`serve/service.py` 1441-1442) - and `/props` answers `video` false with
/// the capability list at the fixed three.
#[tokio::test]
async fn the_dynamic_image_only_model_lists_image_modalities() {
    let (server, _tx, _engine) = raised_with(Some(true), Some(false), None).await;

    let (status, body) = server.get_json("/v1/models").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["data"][0]["architecture"]["input_modalities"],
        json!(["text", "image"]),
        "the model reads no video: {body}"
    );

    let (status, body) = server.get_json("/props").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["modalities"], json!({"vision": true, "video": false}), "{body}");
    assert_eq!(
        body["basalt"]["capabilities"],
        json!(["answer_now", "logprobs", "documents"]),
        "{body}"
    );
}

/// The vision-OFF model (the qwen3.8 shape): `/v1/models` lists `["text"]`
/// (Python's `self.vision is None`, `serve/service.py` 122-123), `/v1/status`
/// answers the vision block false, and `/props` answers both records false -
/// `video_on` is false by rule (`serve/service.py` 1441-1442).
#[tokio::test]
async fn the_vision_off_model_lists_text_only() {
    let (server, _tx, _engine) = raised_with(Some(false), None, None).await;

    let (status, body) = server.get_json("/v1/models").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["data"][0]["architecture"]["input_modalities"],
        json!(["text"]),
        "the vision is off: {body}"
    );

    let (status, body) = server.get_json("/v1/status").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["vision"],
        json!({"enabled": false, "available": false, "error": null}),
        "{body}"
    );

    let (status, body) = server.get_json("/props").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["modalities"], json!({"vision": false, "video": false}), "{body}");
}

/// The vision on but the engine's `VIDEO ` line has NOT arrived (the watch
/// stands empty before READY): Python's `video_on` reads the silence false
/// (`bool(state) and state.startswith("on")`, `serve/service.py` 1443-1445) -
/// never an invented true - until the line says `on...`.
#[tokio::test]
async fn an_unspoken_video_line_reads_video_off_until_the_engine_says() {
    let (server, tx, _engine) = raised_with(Some(true), Some(true), Some(None)).await;
    let tx = tx.expect("the watch stands for this shape");

    let (status, body) = server.get_json("/v1/models").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["data"][0]["architecture"]["input_modalities"],
        json!(["text", "image"]),
        "the engine has not said whether it reads video: {body}"
    );
    let (status, body) = server.get_json("/props").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["modalities"]["video"], json!(false), "{body}");

    // The line lands: the same routes now answer video ON - the live read, not
    // a start-up figure.
    tx.send(Some("on FFmpeg 8".to_string()))
        .expect("the watch takes the line");
    let (status, body) = server.get_json("/v1/models").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["data"][0]["architecture"]["input_modalities"],
        json!(["text", "image", "video"]),
        "the engine's VIDEO line says on: {body}"
    );
    let (status, body) = server.get_json("/props").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["modalities"]["video"], json!(true), "{body}");
}

/// The generic adapter's shape - static facts with NO vision record: the
/// models row lists `["text"]` (Python's `self.vision is None`), the status
/// vision block answers false (the facts' record read the way `/health` reads
/// it), and `/props` stands `null` for both records - never an invented
/// figure.
#[tokio::test]
async fn a_model_with_no_vision_record_stands_null_and_text() {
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

    let (status, body) = server.get_json("/v1/models").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["data"][0]["architecture"]["input_modalities"],
        json!(["text"]),
        "{body}"
    );

    let (status, body) = server.get_json("/v1/status").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["vision"],
        json!({"enabled": false, "available": false, "error": null}),
        "{body}"
    );

    let (status, body) = server.get_json("/props").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["modalities"], json!({"vision": null, "video": null}), "{body}");
}

/// The `asleep` word's true side (`MV1b` slice 7): a model the core's books
/// stand asleep - the `/sleep` control's own answer, read back through the
/// list - answers `asleep: true` (Python's
/// `getattr(self.engine, "asleep", False) is True`, `serve/service.py` 119).
/// The row still lists the model with the same keys; the `status.value` word
/// stays the core's reading (TG1a's territory), which this test does not
/// re-assert.
#[tokio::test]
async fn an_asleep_model_lists_asleep_true() {
    let (server, _tx, _engine) = raised_with(Some(true), Some(true), Some(Some("on FFmpeg 8".to_string()))).await;
    let (status, body) = server.post("/sleep", json!({})).await;
    assert_eq!(status, 200, "/sleep: {body}");
    assert_eq!(body["status"], json!("asleep"), "/sleep: {body}");
    let (status, body) = server.get_json("/v1/models").await;
    assert_eq!(status, 200, "{body}");
    let row = &body["data"][0];
    assert_eq!(row["id"], json!(MODEL), "{body}");
    assert_eq!(
        row["asleep"],
        json!(true),
        "the core's books stand the model asleep (service.py 119): {body}"
    );
}

// The media success path: the check passes, the request reaches the engine.

/// A model whose vision is KNOWN on answers an image and a video request with
/// 200 on every generation route, streamed and not: the media check passes
/// (`mv1a_media.rs`/`mv1a_media_video.rs` pin the refusals' side), the request
/// reaches the engine - the fake engine's `last_request()` carries the message
/// list with the media part, source byte for byte - and the fake engine, which
/// answers whatever it is asked, answers 200. What a 200 here proves is the
/// server's half: the check passed and the request arrived whole. That a real
/// encoder reads the source and the GENI embeddings come out is the window's
/// half (`mv1b-vision-check.md`).
#[tokio::test]
async fn a_vision_on_model_answers_image_and_video_requests_with_200_on_every_route() {
    let (server, _tx, engine) = raised_with(Some(true), Some(true), Some(Some("on FFmpeg 8".to_string()))).await;
    for route in ROUTES {
        for (parts, video) in [
            (vec![text(route), image(route)], false),
            (vec![text(route), video(route)], true),
        ] {
            for stream in [false, true] {
                let mut body = body_for(route, parts.clone());
                if stream {
                    body["stream"] = json!(true);
                }
                let (status, answer) = server.post(route, body.clone()).await;
                assert_eq!(
                    200, status,
                    "{route} stream={stream}: a media request of a model whose vision is on was refused: {body} -> {answer}"
                );
                // The receipt: the engine's last request is the message list
                // with the media part the route built, its source carried
                // unchanged (`ContentPart::Image`/`Video` carry the values as
                // sent).
                let asked = engine.last_request().expect("the engine was asked");
                let Prompt::Messages(messages) = &asked.input else {
                    panic!("{route} stream={stream}: the request did not arrive as a message list: {body}");
                };
                let source = if video { VDATA } else { DATA };
                let carried = messages.iter().any(|message| {
                    message.content.iter().any(|part| match part {
                        ContentPart::Image { url } | ContentPart::Video { url, .. } => url == source,
                        ContentPart::Text(_) | ContentPart::Document { .. } => false,
                    })
                });
                assert!(
                    carried,
                    "{route} stream={stream}: the engine's last request carries no {source:?} media part: {body}"
                );
            }
        }
    }
}
