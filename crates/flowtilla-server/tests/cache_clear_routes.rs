use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::basalt::wire::CacheValue;
use flowtilla_engine::fake::{FakeBackend, FakeCache};
use flowtilla_engine::outcome::EngineError;
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::routes::ServerConfig;
use flowtilla_server::testing::TestServer;
use serde_json::json;

#[path = "support/ops.rs"]
mod ops_support;

const NO_CACHE: &str = "this engine has no conversation cache";
const NOT_LOADED: &str = "the model is not loaded: the cache is emptied in the running engine";
const CACHE_TIMEOUT: &str = "the engine did not answer the CACHE CLEAR command";

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn figures(conversations: u64, ram_mib: u64, disk_conversations: u64, disk_mib: u64) -> FakeCache {
    FakeCache::Figures(vec![
        ("conversations".to_string(), CacheValue::Int(conversations)),
        ("ram_mib".to_string(), CacheValue::Int(ram_mib)),
        ("disk_conversations".to_string(), CacheValue::Int(disk_conversations)),
        ("disk_mib".to_string(), CacheValue::Int(disk_mib)),
    ])
}

fn failed(message: &str) -> FakeCache {
    FakeCache::Error(EngineError::Failed {
        message: message.to_string(),
        kind: "engine_error".to_string(),
        status: None,
    })
}

fn cache_engine(name: &str, answer: Option<FakeCache>) -> Arc<FakeBackend> {
    let builder = FakeBackend::builder(name);
    Arc::new(match answer {
        Some(answer) => builder.clear_cache(answer).build(),
        None => builder.build(),
    })
}

async fn started_with<F>(
    models: &[&str],
    engines: Vec<Arc<FakeBackend>>,
    configure: F,
) -> Result<TestServer, Box<dyn std::error::Error>>
where
    F: Fn(&mut ServerConfig),
{
    let backends = engines
        .into_iter()
        .map(|engine| engine as Arc<dyn ReplicaBackend>)
        .collect();
    ops_support::start_raised(models, backends, configure).await
}

async fn started(models: &[&str], engines: Vec<Arc<FakeBackend>>) -> Result<TestServer, Box<dyn std::error::Error>> {
    started_with(models, engines, |_| {}).await
}

#[tokio::test]
async fn cache_without_method_is_409() -> TestResult {
    let server = started(&["basalt"], vec![cache_engine("basalt", None)]).await?;
    let (status, body) = server.post("/v1/cache/clear", json!({})).await;
    assert_eq!(status, 409, "{body}");
    assert_eq!(body["error"]["type"], "server_error", "{body}");
    assert_eq!(body["error"]["message"], NO_CACHE, "{body}");
    Ok(())
}

#[tokio::test]
async fn cache_figures_are_returned() -> TestResult {
    let server = started(&["basalt"], vec![cache_engine("basalt", Some(figures(3, 12, 4, 56)))]).await?;
    let (status, body) = server.post("/v1/cache/clear", json!({})).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body,
        json!({
            "status": "ok",
            "conversations": 3,
            "ram_mib": 12,
            "disk_conversations": 4,
            "disk_mib": 56,
            "models": [{
                "model": "basalt",
                "status": "ok",
                "conversations": 3,
                "ram_mib": 12,
                "disk_conversations": 4,
                "disk_mib": 56
            }]
        }),
        "{body}"
    );
    Ok(())
}

#[tokio::test]
async fn failed_timed_out_and_died_keep_python_statuses() -> TestResult {
    let cases = [
        (
            failed("the model is asleep: wake it first"),
            409,
            "the model is asleep: wake it first",
        ),
        (
            FakeCache::Error(EngineError::TimedOut {
                op: "clear_cache",
                after_s: 300,
            }),
            504,
            CACHE_TIMEOUT,
        ),
        (
            FakeCache::Error(EngineError::Died {
                note: "the engine exited".to_string(),
            }),
            503,
            "the engine exited",
        ),
    ];
    for (answer, expected_status, expected_message) in cases {
        let server = started(&["basalt"], vec![cache_engine("basalt", Some(answer))]).await?;
        let (status, body) = server.post("/v1/cache/clear", json!({})).await;
        assert_eq!(status, expected_status, "{body}");
        assert_eq!(body["error"]["type"], "server_error", "{body}");
        assert_eq!(body["error"]["message"], expected_message, "{body}");
    }
    Ok(())
}

#[tokio::test]
async fn other_engine_errors_are_500() -> TestResult {
    let server = started(
        &["basalt"],
        vec![cache_engine("basalt", Some(FakeCache::Error(EngineError::Busy)))],
    )
    .await?;
    let (status, body) = server.post("/v1/cache/clear", json!({})).await;
    assert_eq!(status, 500, "{body}");
    assert_eq!(body["error"]["message"], "the engine is busy", "{body}");
    Ok(())
}

#[tokio::test]
async fn two_models_return_ok_totals_and_an_error_row() -> TestResult {
    let a = cache_engine("A", Some(failed("A refused the clear")));
    let b = cache_engine("B", Some(figures(7, 70, 8, 80)));
    let server = started_with(&["A", "B"], vec![a, b], |cfg| {
        cfg.co_resident = true;
        cfg.control_wait = Duration::from_secs(5);
    })
    .await?;
    let (status, body) = server.post("/v1/cache/clear", json!({})).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["status"], "ok", "{body}");
    assert_eq!(body["conversations"], 7, "{body}");
    assert_eq!(body["ram_mib"], 70, "{body}");
    assert_eq!(body["disk_conversations"], 8, "{body}");
    assert_eq!(body["disk_mib"], 80, "{body}");
    assert_eq!(
        body["models"],
        json!([
            {
                "model": "B",
                "status": "ok",
                "conversations": 7,
                "ram_mib": 70,
                "disk_conversations": 8,
                "disk_mib": 80
            },
            {"model": "A", "status": "error", "error": "A refused the clear"}
        ]),
        "{body}"
    );
    Ok(())
}

#[tokio::test]
async fn every_replica_of_the_shown_model_is_asked() -> TestResult {
    let first = cache_engine("basalt", Some(figures(1, 2, 3, 4)));
    let second = cache_engine("basalt", Some(figures(10, 20, 30, 40)));
    let server = TestServer::start_pool(
        "basalt",
        vec![first as Arc<dyn ReplicaBackend>, second as Arc<dyn ReplicaBackend>],
    )
    .await?;
    server.raise().await?;
    let (status, body) = server.post("/v1/cache/clear", json!({})).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["conversations"], 11, "{body}");
    assert_eq!(body["ram_mib"], 22, "{body}");
    assert_eq!(body["disk_conversations"], 33, "{body}");
    assert_eq!(body["disk_mib"], 44, "{body}");
    assert_eq!(body["models"].as_array().map(Vec::len), Some(2), "{body}");
    assert!(
        body["models"]
            .as_array()
            .is_some_and(|rows| rows.iter().all(|row| row["status"] == "ok")),
        "{body}"
    );
    Ok(())
}

#[tokio::test]
async fn a_second_replica_error_is_a_row() -> TestResult {
    let first = cache_engine("basalt", Some(figures(1, 2, 3, 4)));
    let second = cache_engine("basalt", Some(failed("refused")));
    let server = TestServer::start_pool(
        "basalt",
        vec![first as Arc<dyn ReplicaBackend>, second as Arc<dyn ReplicaBackend>],
    )
    .await?;
    server.raise().await?;
    let (status, body) = server.post("/v1/cache/clear", json!({})).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["conversations"], 1, "{body}");
    assert_eq!(body["ram_mib"], 2, "{body}");
    assert_eq!(body["disk_conversations"], 3, "{body}");
    assert_eq!(body["disk_mib"], 4, "{body}");
    assert_eq!(
        body["models"],
        json!([
            {
                "model": "basalt",
                "status": "ok",
                "conversations": 1,
                "ram_mib": 2,
                "disk_conversations": 3,
                "disk_mib": 4
            },
            {"model": "basalt", "status": "error", "error": "refused"}
        ]),
        "{body}"
    );
    Ok(())
}

#[tokio::test]
async fn a_primary_replica_error_is_raised() -> TestResult {
    let first = cache_engine("basalt", Some(failed("refused")));
    let second = cache_engine("basalt", Some(figures(10, 20, 30, 40)));
    let server = TestServer::start_pool(
        "basalt",
        vec![first as Arc<dyn ReplicaBackend>, second as Arc<dyn ReplicaBackend>],
    )
    .await?;
    server.raise().await?;
    let (status, body) = server.post("/v1/cache/clear", json!({})).await;
    assert_eq!(status, 409, "{body}");
    assert_eq!(body["error"]["type"], "server_error", "{body}");
    assert_eq!(body["error"]["message"], "refused", "{body}");
    Ok(())
}

#[tokio::test]
async fn not_loaded_shown_alone_is_409() -> TestResult {
    let engine = cache_engine("basalt", Some(figures(1, 2, 3, 4)));
    let server = TestServer::start_cold_with(&["basalt"], vec![engine as Arc<dyn ReplicaBackend>], |_| {}).await?;
    let (status, body) = server.post("/v1/cache/clear", json!({})).await;
    assert_eq!(status, 409, "{body}");
    assert_eq!(body["error"]["type"], "server_error", "{body}");
    assert_eq!(body["error"]["message"], NOT_LOADED, "{body}");
    let server = TestServer::start(&["basalt"], Vec::new()).await?;
    let (status, body) = server.post("/v1/cache/clear", json!({})).await;
    assert_eq!(status, 409, "{body}");
    assert_eq!(body["error"]["message"], NOT_LOADED, "{body}");
    Ok(())
}

#[tokio::test]
async fn cache_route_keeps_the_control_gates() -> TestResult {
    let server = started_with(&["basalt"], vec![cache_engine("basalt", None)], |cfg| {
        cfg.api_key = "s3cret".to_string();
    })
    .await?;
    let (status, _) = server.post("/v1/cache/clear", json!({})).await;
    assert_eq!(status, 401);
    let (status, _) = server
        .post_json("/v1/cache/clear", b"{}".to_vec(), &[("authorization", "Bearer wrong")])
        .await;
    assert_eq!(status, 401);
    let (status, body) = server
        .post_json(
            "/v1/cache/clear",
            b"{}".to_vec(),
            &[
                ("authorization", "Bearer s3cret"),
                ("origin", "http://evil.example.com"),
            ],
        )
        .await;
    assert_eq!(status, 403, "{body}");
    assert_eq!(
        body["error"]["message"], "the conversation cache can be emptied only from the server's own page",
        "{body}"
    );
    let plain = started(&["basalt"], vec![cache_engine("basalt", None)]).await?;
    let (status, _) = plain
        .post_json("/v1/cache/clear", b"{}".to_vec(), &[("content-type", "text/plain")])
        .await;
    assert_eq!(status, 415);
    let (status, _) = plain.get_json("/v1/cache/clear").await;
    assert_ne!(status, 200);
    assert_eq!(status, 404);
    Ok(())
}

#[tokio::test]
async fn hanging_engine_hits_the_cache_route_bound() -> TestResult {
    let server = started_with(
        &["basalt"],
        vec![cache_engine("basalt", Some(FakeCache::Hang))],
        |cfg| cfg.cache_timeout = Duration::from_millis(100),
    )
    .await?;
    let (status, body) =
        tokio::time::timeout(Duration::from_secs(5), server.post("/v1/cache/clear", json!({}))).await?;
    assert_eq!(status, 504, "{body}");
    assert_eq!(body["error"]["type"], "server_error", "{body}");
    assert_eq!(body["error"]["message"], CACHE_TIMEOUT, "{body}");
    Ok(())
}
