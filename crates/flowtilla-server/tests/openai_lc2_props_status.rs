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
/// the model file, vision on and video off, autoload on, one dialect cap, no
/// batch and no elastic KV.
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
/// the dropped `mirostat`, the trailing `n_predict`, the `build_info` line and
/// the `basalt` block.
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
            "basalt",
        ],
        "the Python's key order: {body}"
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

/// Video on is the fifth capability, after the fixed three.
#[tokio::test]
async fn video_on_adds_the_video_capability() {
    let mut facts = basalt_facts();
    facts.video = Some(true);
    let server = loaded_server(Some(facts)).await;
    let (status, body) = server.get_json("/props").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["modalities"]["video"], json!(true), "{body}");
    assert_eq!(
        body["basalt"]["capabilities"],
        json!(["answer_now", "logprobs", "documents", "video"]),
        "{body}"
    );
}

/// Video with NO record stands `null`, never an invented `false` or `true`
/// (the review's MEDIUM (2b)): vision on and no video-state source at start-up
/// - the encoder's `VIDEO` line and the `FFmpeg` check have none, a filed LOW
/// followup - leaves `Facts::video` `None`, so `/props` answers `null` and the
/// `basalt` block's capability list stays at the fixed three. Python's `false`
/// stands only where `video_on` is false BY RULE (vision none,
/// `serve/service.py` 1441-1442), which the vision-off fact carries as
/// `Some(false)` - never a guess.
#[tokio::test]
async fn video_without_a_record_stands_null() {
    let mut facts = basalt_facts();
    facts.video = None;
    let server = loaded_server(Some(facts)).await;
    let (status, body) = server.get_json("/props").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["modalities"], json!({"vision": true, "video": null}), "{body}");
    assert_eq!(
        body["basalt"]["capabilities"],
        json!(["answer_now", "logprobs", "documents"]),
        "{body}"
    );
}

/// The `basalt` block is Basalt's own - another engine gets the `build_info`
/// line and no block - and the line itself needs the version.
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
}

/// `/v1/status` of the loaded model with the basalt facts: the two words plus
/// the engine half in the Python's order, the concurrency floors at one (the
/// facts carry batch 0).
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
        ],
        "the Python's key order: {body}"
    );
}
