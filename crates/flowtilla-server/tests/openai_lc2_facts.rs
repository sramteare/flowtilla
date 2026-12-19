//! Task LC2 run (g1): the per-model engine facts `ServerConfig` carries -
//! [`Facts`], what `/props` and `/v1/status` add beyond the core's books (Python
//! `serve/handler.py` 945-980 `_props` and `serve/service.py` 1297-1340
//! `v1_status`, basalt-live-main @ 0db0a4faa, which read `engine.info`,
//! `engine.max_context`, `slot_stats()`, `template.source`, `sampling_defaults`,
//! `svc.vision`, `svc.video_on()`, `dict(dialect.caps)` and `engine.batch`).
//!
//! The hook is the [`EngineFacts`] closure LC5 fills from the engine adapter;
//! the routes are the next run's, so these tests only read the closure back.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use flowtilla_router::api::ModelId;
use flowtilla_server::facts::{EngineFacts, Facts};
use flowtilla_server::routes::ServerConfig;

#[test]
fn an_unwired_server_config_has_no_facts_for_any_model() {
    // Nothing is wired until LC5 fills the port, so every model is "no facts"
    // and both routes answer as the Python does for a model the engine has not
    // answered for.
    let cfg = ServerConfig::default();
    assert!(
        cfg.engine_facts.of_model(ModelId(1)).is_none(),
        "the default config answers no facts"
    );
    assert!(
        cfg.engine_facts.of_model(ModelId(0)).is_none(),
        "and not for the first model either"
    );
}

#[test]
fn a_server_config_holds_the_facts_of_the_models_the_engine_answered_for() {
    let basalt = Facts {
        engine: "basalt".into(),
        n_ctx: 4096,
        ..Facts::default()
    };
    let served = basalt.clone();
    let facts = EngineFacts::from_fn(move |model| {
        // Model 1 is the one whose engine has answered; model 2 has not.
        if model == ModelId(1) {
            Some(served.clone())
        } else {
            None
        }
    });
    let cfg = ServerConfig {
        engine_facts: facts,
        ..ServerConfig::default()
    };
    let answered = cfg.engine_facts.of_model(ModelId(1)).expect("model 1 has facts");
    assert_eq!(answered.engine, "basalt");
    assert_eq!(answered.n_ctx, 4096, "the context the engine serves");
    assert_eq!(answered, basalt, "the whole struct reads back as set");
    assert!(cfg.engine_facts.of_model(ModelId(2)).is_none(), "model 2 has none");
}
