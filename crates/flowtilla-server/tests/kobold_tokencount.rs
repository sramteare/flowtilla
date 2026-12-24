#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use flowtilla_engine::generate::{ChatMessage, ReasoningSpec, ToolSpec};
use flowtilla_router::api::ModelId;
use flowtilla_server::model_text::ModelText;
use flowtilla_server::testing::TestServer;
use serde_json::Value;

const FIRST: ModelId = ModelId(1);
const SECOND: ModelId = ModelId(2);

struct FakeText {
    tokens_per_byte: usize,
    parse_special: AtomicBool,
}

impl FakeText {
    fn new(tokens_per_byte: usize) -> Self {
        Self {
            tokens_per_byte,
            parse_special: AtomicBool::new(false),
        }
    }
}

impl ModelText for FakeText {
    fn tokenize(&self, text: &str, parse_special: bool) -> Vec<u32> {
        self.parse_special.store(parse_special, Ordering::SeqCst);
        vec![0; text.len() * self.tokens_per_byte]
    }

    fn detokenize(&self, tokens: &[u32]) -> Result<String, String> {
        let bytes = tokens
            .iter()
            .map(|token| u8::try_from(*token).map_err(|_| "token out of range".to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn render(
        &self,
        _messages: &[ChatMessage],
        _tools: &[ToolSpec],
        _reasoning_effort: &ReasoningSpec,
        _response_format: Option<&Value>,
    ) -> Result<String, String> {
        Err("unused".to_string())
    }
}

async fn one_model(port: Arc<FakeText>) -> TestServer {
    TestServer::start_with(&["basalt"], Vec::new(), |cfg| {
        cfg.model_text.insert(FIRST, port);
    })
    .await
    .expect("the server starts")
}

async fn response_body(response: axum::response::Response) -> Vec<u8> {
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap()
        .to_vec()
}

async fn post(server: &TestServer, path: &str, body: Vec<u8>) -> (u16, Vec<u8>) {
    let response = server.response(server.build_post(path, body, &[])).await;
    let status = response.status().as_u16();
    let body = response_body(response).await;
    (status, body)
}

fn request_body(body: &Value) -> Vec<u8> {
    if let Value::String(text) = body {
        text.as_bytes().to_vec()
    } else {
        serde_json::to_vec(body).unwrap()
    }
}

#[tokio::test]
async fn kobold_tokencount_matches_python_goldens() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/kobold/answers.json");
    let text = std::fs::read_to_string(path).unwrap();
    let golden: Value = serde_json::from_str(&text).unwrap();
    let cases = golden["cases"].as_array().unwrap();
    let cases = cases
        .iter()
        .filter(|case| case["name"].as_str().is_some_and(|name| name.starts_with("t_")))
        .collect::<Vec<_>>();
    assert_eq!(cases.len(), 5);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let path = case["path"].as_str().unwrap();
        let expected_status = u16::try_from(case["status"].as_u64().unwrap()).unwrap();
        let expected_raw = case["raw"].as_str().unwrap();
        let server = one_model(Arc::new(FakeText::new(1))).await;
        let (status, raw) = post(&server, path, request_body(&case["body"])).await;
        assert_eq!(status, expected_status, "{name}");
        assert_eq!(raw.as_slice(), expected_raw.as_bytes(), "{name}");
    }
}

#[tokio::test]
async fn tokencount_counts_with_parse_special_true() {
    let port = Arc::new(FakeText::new(1));
    let server = one_model(port.clone()).await;
    let (status, _) = post(&server, "/api/extra/tokencount", br#"{"prompt":"hi"}"#.to_vec()).await;
    assert_eq!(status, 200);
    assert!(port.parse_special.load(Ordering::SeqCst));
}

#[tokio::test]
async fn tokencount_on_two_models_needs_no_model_name() {
    let port_a = Arc::new(FakeText::new(1));
    let port_b = Arc::new(FakeText::new(2));
    let server = TestServer::start_with(&["a", "b"], Vec::new(), |cfg| {
        cfg.model_text.insert(FIRST, port_a);
        cfg.model_text.insert(SECOND, port_b);
    })
    .await
    .expect("the server starts");

    let (status, raw) = post(&server, "/api/extra/tokencount", br#"{"prompt":"hi"}"#.to_vec()).await;
    assert_eq!(status, 200);
    assert_eq!(raw, br#"{"results": [{"value": 2}]}"#.to_vec());

    let (status, raw) = post(
        &server,
        "/api/extra/tokencount",
        br#"{"prompt":"hi","model":"b"}"#.to_vec(),
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(raw, br#"{"results": [{"value": 4}]}"#.to_vec());

    let (status, _) = post(
        &server,
        "/api/extra/tokencount",
        br#"{"prompt":"hi","model":"nope"}"#.to_vec(),
    )
    .await;
    assert_eq!(status, 404);
}
