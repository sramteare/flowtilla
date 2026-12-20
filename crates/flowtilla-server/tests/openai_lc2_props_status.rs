//! Task LC2 run (g2): the two status routes over the engine facts - `/props`
//! answering the Python's dict in its key order and `/v1/status` the engine
//! half of `v1_status()` (Python `serve/handler.py` 945-980 `_props` and
//! `serve/service.py` 1297-1330 `v1_status`, basalt-live-main @ 0db0a4faa).
//!
//! Rule 0 is the first test: with the facts hook answering `None` - the
//! default config - both routes answer today's bodies exactly. The rest drive
//! the facts through `TestServer::start_with` with `cfg.engine_facts` wired,
//! on the server that marks its model loaded, and read both the value and the
//! key order of the answers.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use flowtilla_server::facts::{EngineFacts, Facts};
use flowtilla_server::testing::TestServer;
use serde_json::json;

/// The basalt facts of the parity rows: context 4096, two slots, the template
/// `T`, four sampling defaults of which the route keeps three and renames two,
/// the model file, the engine binary `/opt/engine-a/basalt`, vision on and
/// video off, autoload on, one dialect cap, no batch and no elastic KV.
fn basalt_facts() -> Facts {
    let sampling = json!({
        "temperature": 0.6,
        "repetition_penalty": 1.1,
        "penalty_last_n": 64,
        "mirostat": 0,
    });
    let caps = json!({"tools": true});
    Facts {
        engine: "basalt".into(),
        version: Some("0.7.1".into()),
        engine_bin: Some("/opt/engine-a/basalt".into()),
        flags_checked: None,
        n_ctx: 4096,
        total_slots: 2,
        chat_template: "T".into(),
        sampling_defaults: sampling.as_object().expect("an object").clone(),
        model_path: Some("/m.gguf".into()),
        vision: Some(true),
        video: Some(false),
        autoload: true,
        dialect_caps: caps.as_object().expect("an object").clone(),
        batch: 0,
        elastic_kv_ceiling: None,
        fit_max_tokens: false,
    }
}

fn facts_for_every_model(facts: Facts) -> EngineFacts {
    EngineFacts::from_fn(move |_model| Some(facts.clone()))
}

/// The one-model server showing `A`, loaded in the core's books, with these
/// engine facts - `None` leaves the default config, which answers no facts.
async fn loaded_server(facts: Option<Facts>) -> TestServer {
    TestServer::start_with(&["A"], Vec::new(), |cfg| {
        if let Some(facts) = facts {
            cfg.engine_facts = facts_for_every_model(facts);
        }
    })
    .await
    .expect("server")
}

/// The one-model server showing `A` with this whole facts table - the video
/// tests need the vision/reads-video/replica/`VIDEO `-watch tables filled the
/// way the start-up wiring fills them, not the static facts alone.
async fn loaded_server_with(engine: EngineFacts) -> TestServer {
    TestServer::start_with(&["A"], Vec::new(), |cfg| {
        cfg.engine_facts = engine;
    })
    .await
    .expect("server")
}

/// The model's id in the one-model servers: the core hands ids out from 1.
const MODEL_A: flowtilla_router::api::ModelId = flowtilla_router::api::ModelId(1);

/// The replica the facts table stands the model on.
const REPLICA: flowtilla_router::api::ReplicaId = flowtilla_router::api::ReplicaId(1);

/// The facts table of a Basalt model with image input on and video reading:
/// the vision map and the reads-video map filled, the model on `REPLICA`, and
/// the replica's `VIDEO ` watch carrying `line`. Returns the server and the
/// watch's sender, so a test may move the line (`None`: the engine has not
/// said yet); the sender must stay alive through the test - a dropped sender
/// leaves the watch readable at its last value, but a test that drives the
/// line holds it.
async fn video_wired_server(line: Option<&str>) -> (TestServer, tokio::sync::watch::Sender<Option<String>>) {
    let (tx, rx) = tokio::sync::watch::channel(line.map(str::to_string));
    let facts = EngineFacts::from_fn(|_| Some(basalt_facts()))
        .with_vision(std::collections::BTreeMap::from([(MODEL_A, true)]))
        .with_reads_video(std::collections::BTreeMap::from([(MODEL_A, true)]))
        .with_video(std::collections::BTreeMap::from([(REPLICA, rx)]))
        .with_replicas(std::collections::BTreeMap::from([(MODEL_A, REPLICA)]));
    (loaded_server_with(facts).await, tx)
}

/// Rule 0: with no facts anywhere - the default hook - both routes answer
/// exactly the bodies they answered before the facts existed.
#[tokio::test]
async fn without_facts_both_routes_answer_exactly_as_today() {
    let server = loaded_server(None).await;
    let (status, body) = server.get_json("/props").await;
    assert_eq!(
        (status, body.clone()),
        (200, json!({"model_alias": "A", "is_sleeping": false})),
        "{body}"
    );
    let (status, body) = server.get_json("/v1/status").await;
    assert_eq!(
        (status, body.clone()),
        (200, json!({"service": "basalt", "model": "A"})),
        "{body}"
    );
}

/// The basalt facts answered in full by `/props`: the Python's dict, in the
/// Python's key order, with the renames (`repeat_penalty`, `repeat_last_n`),
/// the dropped `mirostat`, the trailing `n_predict`, the `build_info` line,
/// the Flowtilla-only `engine_bin` (EU3 step B: the model's engine binary,
/// after `build_info`, before the `basalt` block) and the `basalt` block.
#[tokio::test]
async fn basalt_facts_answer_the_full_props() {
    let server = loaded_server(Some(basalt_facts())).await;
    let (status, body) = server.get_json("/props").await;
    assert_eq!(status, 200, "{body}");
    let expected = json!({
        "default_generation_settings": {
            "n_ctx": 4096,
            "params": {
                "temperature": 0.6,
                "repeat_penalty": 1.1,
                "repeat_last_n": 64,
                "n_predict": -1,
            },
        },
        "total_slots": 2,
        "model_alias": "A",
        "chat_template": "T",
        "modalities": {"vision": true, "video": false},
        "models_autoload": true,
        "is_sleeping": false,
        "chat_template_caps": {"tools": true},
        "model_path": "/m.gguf",
        "build_info": "basalt 0.7.1",
        "engine_bin": "/opt/engine-a/basalt",
        "basalt": {
            "version": "0.7.1",
            "capabilities": ["answer_now", "logprobs", "documents"],
        },
    });
    assert_eq!(body, expected, "{body}");
    let keys: Vec<&str> = body
        .as_object()
        .expect("an object")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        keys,
        [
            "default_generation_settings",
            "total_slots",
            "model_alias",
            "chat_template",
            "modalities",
            "models_autoload",
            "is_sleeping",
            "chat_template_caps",
            "model_path",
            "build_info",
            "engine_bin",
            "basalt",
        ],
        "the Python's key order, the Flowtilla engine_bin after build_info: {body}"
    );
    let params: Vec<&str> = body["default_generation_settings"]["params"]
        .as_object()
        .expect("params")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        params,
        ["temperature", "repeat_penalty", "repeat_last_n", "n_predict"],
        "the kept names in the engine's order, renames applied, n_predict last: {body}"
    );
}

/// Video on is the fifth capability, after the fixed three - and the LIVE
/// rule decides it (`MV1b` slice 7): the model's engine `VIDEO ` line says
/// `on...`, so `/props` answers `modalities.video` true and the capability
/// list grows `video` (Python's `svc.video_on()`, `serve/handler.py` 969,
/// 978-980).
#[tokio::test]
async fn video_on_adds_the_video_capability() {
    let (server, _tx) = video_wired_server(Some("on FFmpeg 8")).await;
    let (status, body) = server.get_json("/props").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["modalities"]["video"], json!(true), "{body}");
    assert_eq!(
        body["basalt"]["capabilities"],
        json!(["answer_now", "logprobs", "documents", "video"]),
        "{body}"
    );
}

/// The LIVE rule's other sides (`MV1b` slice 7): the engine's `VIDEO ` line
/// not `on...` - the silence before READY, an `off <reason>` line - and the
/// model that reads no video all answer `modalities.video` false, never an
/// invented true, and the capability list stays at the fixed three.
#[tokio::test]
async fn video_off_lines_and_silence_answer_false() {
    for line in [None, Some("off FFmpeg not found")] {
        let (server, _tx) = video_wired_server(line).await;
        let (status, body) = server.get_json("/props").await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            body["modalities"],
            json!({"vision": true, "video": false}),
            "{body} line {line:?}"
        );
        assert_eq!(
            body["basalt"]["capabilities"],
            json!(["answer_now", "logprobs", "documents"]),
            "{body} line {line:?}"
        );
    }
}

/// Video with NO vision record stands `null`, never an invented `false` or
/// `true`: the generic adapter's facts carry no vision record (Flowtilla wires
/// no vision of its own for a generic engine), and `/props` answers `null` for
/// both modalities' records it holds none of. Python's `false` stands only
/// where `video_on` is false BY RULE (vision none, `serve/service.py`
/// 1441-1442), which the vision-off fact carries as `Some(false)`.
#[tokio::test]
async fn video_without_a_vision_record_stands_null() {
    let mut facts = basalt_facts();
    facts.vision = None;
    facts.video = None;
    let server = loaded_server(Some(facts)).await;
    let (status, body) = server.get_json("/props").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["modalities"], json!({"vision": null, "video": null}), "{body}");
    assert_eq!(
        body["basalt"]["capabilities"],
        json!(["answer_now", "logprobs", "documents"]),
        "{body}"
    );
}

/// The vision on but NO dialect record (the reads-video map holds nothing for
/// the model): Python's `not self.dialect.video_pad` reads false - the model
/// reads no video - so `video_on` answers false by rule, never an invented
/// figure (`MV1b` slice 7). Production's Basalt models always carry the
/// dialect record; this is the rule's shape, not the wiring's.
#[tokio::test]
async fn video_without_a_dialect_record_answers_false_by_rule() {
    let mut facts = basalt_facts();
    facts.video = None;
    let server = loaded_server(Some(facts)).await;
    let (status, body) = server.get_json("/props").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["modalities"], json!({"vision": true, "video": false}), "{body}");
}

/// The `basalt` block is Basalt's own - another engine gets the `build_info`
/// line and no block - and the line itself needs the version. A model whose
/// facts hold no engine binary (the generic adapter's OpenAI-compatible
/// child) gets no `engine_bin` key either (EU3 step B): its `/props` is
/// unchanged from before the key existed.
#[tokio::test]
async fn another_engine_gets_the_build_info_line_and_no_basalt_block() {
    let mut facts = basalt_facts();
    facts.engine = "llama.cpp".into();
    facts.version = Some("b1".into());
    let server = loaded_server(Some(facts.clone())).await;
    let (status, body) = server.get_json("/props").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["build_info"], json!("llama.cpp b1"), "{body}");
    assert!(body.get("basalt").is_none(), "no basalt block: {body}");
    facts.version = None;
    let server = loaded_server(Some(facts)).await;
    let (status, body) = server.get_json("/props").await;
    assert_eq!(status, 200, "{body}");
    assert!(body.get("build_info").is_none(), "no version, no build_info: {body}");
    // EU3 step B: the model with no engine binary has no `engine_bin` key.
    let mut facts = basalt_facts();
    facts.engine_bin = None;
    let server = loaded_server(Some(facts)).await;
    let (status, body) = server.get_json("/props").await;
    assert_eq!(status, 200, "{body}");
    assert!(body.get("engine_bin").is_none(), "no binary, no engine_bin key: {body}");
}

/// `/v1/status` of the loaded model with the basalt facts: the two words plus
/// the engine half in the Python's order, the concurrency floors at one (the
/// facts carry batch 0), and the `vision` block (Python `serve/service.py`
/// 1327: `{"enabled": images, "available": images, "error": None}` with
/// `images = self.vision is not None` - the facts' `Some(true)`).
#[tokio::test]
async fn basalt_facts_answer_the_status_of_the_loaded_model() {
    let server = loaded_server(Some(basalt_facts())).await;
    let (status, body) = server.get_json("/v1/status").await;
    assert_eq!(status, 200, "{body}");
    let expected = json!({
        "service": "basalt",
        "model": "A",
        "loaded": true,
        "loading": false,
        "asleep": false,
        "auto_load": true,
        "engine": "0.7.1",
        "cache_max_tokens": 4096,
        "context": {
            "native": 4096,
            "max_positions": 4096,
            "elastic_kv_ceiling": null,
        },
        "concurrency": {"serving": 1, "requested": 1},
        "vision": {"enabled": true, "available": true, "error": null},
    });
    assert_eq!(body, expected, "{body}");
    let keys: Vec<&str> = body
        .as_object()
        .expect("an object")
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        keys,
        [
            "service",
            "model",
            "loaded",
            "loading",
            "asleep",
            "auto_load",
            "engine",
            "cache_max_tokens",
            "context",
            "concurrency",
            "vision",
        ],
        "the Python's key order: {body}"
    );
}

/// The `vision` block with the vision OFF (`MV1b` slice 7): Python's
/// `images = self.vision is not None` reads false, so `enabled` and
/// `available` both stand false and `error` null (Python's `vision` block
/// never carries an error - `serve/service.py` 1327).
#[tokio::test]
async fn the_vision_block_answers_the_facts_vision_record() {
    let mut facts = basalt_facts();
    facts.vision = Some(false);
    let server = loaded_server(Some(facts)).await;
    let (status, body) = server.get_json("/v1/status").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["vision"],
        json!({"enabled": false, "available": false, "error": null}),
        "{body}"
    );
}

/// EU3 step B: two Basalt models, each launched with its OWN engine binary
/// (step A's per-model `engine-bin`): `/props?model=` answers each model's
/// own binary, never a collapse to one value.
#[tokio::test]
async fn two_basalt_models_show_their_own_engine_bin_on_props() {
    let facts_a = {
        let mut facts = basalt_facts();
        facts.engine_bin = Some("/opt/engine-a/basalt".into());
        facts
    };
    let facts_b = {
        let mut facts = basalt_facts();
        facts.engine_bin = Some("/opt/engine-b/basalt".into());
        facts
    };
    let server = TestServer::start_with(&["A", "B"], Vec::new(), |cfg| {
        cfg.engine_facts = EngineFacts::from_fn(move |model| {
            if model == MODEL_A {
                Some(facts_a.clone())
            } else {
                Some(facts_b.clone())
            }
        });
    })
    .await
    .expect("server");
    let (status, body) = server.get_json("/props?model=A").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["engine_bin"], json!("/opt/engine-a/basalt"), "{body}");
    let (status, body) = server.get_json("/props?model=B").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["engine_bin"], json!("/opt/engine-b/basalt"), "{body}");
}
