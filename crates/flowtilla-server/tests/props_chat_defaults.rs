//! Hook H4, lane E prep 1 R2: `/props` reads the configured per-model sampling
//! defaults.
//!
//! The start-up wiring (hook H2) books each booked model's merged sampling
//! defaults into `ServerConfig::sampling_defaults`, and `/props` must answer
//! those for a booked model - the Python reads the service's merged
//! `sampling_defaults` (`basalt @ 0db0a4faa`, `serve/handler.py` 962-966) -
//! while a model it booked none for keeps the engine's facts, exactly as
//! `openai_lc2_props_status.rs` pins.
//!
//! The server starts the way `openai_lc2_props_status.rs` starts one:
//! `TestServer::start_with` with `cfg.engine_facts` wired, on the server that
//! marks its model loaded. The engine's facts here carry a `top_k` the
//! configured rows do not, so a booked model's answer shows the configured
//! rows alone and an unbooked one shows the engine's `top_k`.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use flowtilla_router::api::ModelId;
use flowtilla_server::facts::{EngineFacts, Facts};
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

/// The server's one model's id. The router's model counter never reuses and
/// starts at one (`Ids::next_model`), `Setup::new` books nothing of its own and
/// `TestServer::start_with` books `A` first - so `A` is this id, the key
/// `cfg.sampling_defaults` is booked under (the config's `models[0].0` once the
/// helper has filled it, after `adjust` has run).
const MODEL_A: ModelId = ModelId(1);

/// The engine's facts: context 4096, two slots, the template `T`, one sampling
/// default (`top_k` 5) that differs from the configured rows, the model file,
/// vision on and video off, autoload on, one dialect cap, no batch and no
/// elastic KV - the `basalt_facts()` shape of `openai_lc2_props_status.rs`.
fn engine_facts() -> Facts {
    let sampling = json!({"top_k": 5});
    let caps = json!({"tools": true});
    Facts {
        engine: "basalt".into(),
        version: Some("0.7.1".into()),
        engine_bin: None,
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

/// The one-model server showing `A`, loaded in the core's books, with the
/// engine facts above - and the configured sampling defaults booked for it when
/// given. `None` leaves `cfg.sampling_defaults` empty: the model unbooked.
async fn loaded_server(configured: Option<serde_json::Map<String, Value>>) -> TestServer {
    TestServer::start_with(&["A"], Vec::new(), |cfg| {
        cfg.engine_facts = facts_for_every_model(engine_facts());
        if let Some(sampling) = configured {
            cfg.sampling_defaults.insert(MODEL_A, sampling);
        }
    })
    .await
    .expect("server")
}

/// The answer's `params`, as the ordered list of `(name, value)` pairs the body
/// carries.
fn params_of(body: &Value) -> Vec<(String, Value)> {
    body["default_generation_settings"]["params"]
        .as_object()
        .expect("params")
        .iter()
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect()
}

/// A model the start-up wiring booked sampling defaults for reads them: the
/// configured rows in their own order, the renames applied, `n_predict` last,
/// and the engine's `top_k` nowhere - the configured rows replace the facts.
#[tokio::test]
async fn props_reads_the_configured_sampling_defaults_in_their_order() {
    let mut sampling = serde_json::Map::new();
    sampling.insert("temperature".to_owned(), json!(0.7));
    sampling.insert("seed".to_owned(), json!(42));
    sampling.insert("repetition_penalty".to_owned(), json!(1.1));
    let server = loaded_server(Some(sampling)).await;
    let (status, body) = server.get_json("/props").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        params_of(&body),
        [
            ("temperature".to_owned(), json!(0.7)),
            ("seed".to_owned(), json!(42)),
            ("repeat_penalty".to_owned(), json!(1.1)),
            ("n_predict".to_owned(), json!(-1)),
        ],
        "the configured defaults in their order, renames applied, n_predict last: {body}"
    );
}

/// A model the wiring booked no defaults for keeps the engine's facts: the
/// params are what `generation_params` gives over them, the fallback
/// `openai_lc2_props_status.rs` pins for a facts-answered model.
#[tokio::test]
async fn props_keeps_the_engine_facts_for_a_model_with_no_configured_defaults() {
    let server = loaded_server(None).await;
    let (status, body) = server.get_json("/props").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        params_of(&body),
        [("top_k".to_owned(), json!(5)), ("n_predict".to_owned(), json!(-1)),],
        "the engine's facts, exactly as the route answers them without configured rows: {body}"
    );
}
