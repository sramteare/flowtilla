//! Hook H1, lane E prep 1 R2: the per-model chat defaults `ServerConfig`
//! carries - `chat_defaults` and the ordered `sampling_defaults`, what every
//! request of a model starts from and what `/props` reads its sampling rows
//! from (basalt @ 0db0a4faa, `serve/server.py:509-512`, the merge at
//! `serve/server.py:440`).
//!
//! The start-up wiring is the next run's, so these tests only book the maps by
//! hand and read them back through `chat_defaults_of` and `sampling_defaults_of`.

#![allow(clippy::expect_used)]

use flowtilla_api::openai::request::ChatDefaults;
use flowtilla_router::api::ModelId;
use flowtilla_server::routes::ServerConfig;

const MODEL_A: ModelId = ModelId(1);
const MODEL_B: ModelId = ModelId(2);

#[test]
fn a_fresh_config_has_no_chat_defaults() {
    // Nothing is booked until the start-up wiring fills the maps, so every
    // model starts from the neutral chat defaults and `/props` finds no
    // sampling rows to merge.
    let cfg = ServerConfig::default();
    assert!(cfg.chat_defaults.is_empty(), "no chat defaults booked");
    assert!(cfg.sampling_defaults.is_empty(), "no sampling defaults booked");
    assert_eq!(
        cfg.chat_defaults_of(MODEL_A),
        ChatDefaults::default(),
        "an unbooked model gets the neutral chat defaults"
    );
    assert!(
        cfg.sampling_defaults_of(MODEL_A).is_none(),
        "and no sampling rows for it"
    );
}

#[test]
fn a_booked_model_gets_its_own_defaults() {
    // The wiring books one model's chat defaults and its ordered sampling map;
    // the other model stays unbooked and answers as the Python does for a
    // model with no per-model figures.
    let mut cfg = ServerConfig::default();
    cfg.chat_defaults.insert(
        MODEL_A,
        ChatDefaults {
            reasoning_effort: Some("high".to_owned()),
            ..Default::default()
        },
    );
    let mut sampling = serde_json::Map::new();
    sampling.insert("temperature".to_owned(), serde_json::json!(0.7));
    sampling.insert("seed".to_owned(), serde_json::json!(7));
    cfg.sampling_defaults.insert(MODEL_A, sampling);

    assert_eq!(
        cfg.chat_defaults_of(MODEL_A).reasoning_effort.as_deref(),
        Some("high"),
        "the booked model gets its own chat defaults"
    );
    assert_eq!(
        cfg.chat_defaults_of(MODEL_B),
        ChatDefaults::default(),
        "the unbooked model gets the neutral ones"
    );
    let booked = cfg
        .sampling_defaults_of(MODEL_A)
        .expect("the booked model has its sampling rows");
    let keys: Vec<&str> = booked.keys().map(String::as_str).collect();
    assert_eq!(
        keys,
        ["temperature", "seed"],
        "the sampling rows keep the merged dict's insertion order"
    );
    assert!(
        cfg.sampling_defaults_of(MODEL_B).is_none(),
        "the unbooked model has no sampling rows"
    );
}
