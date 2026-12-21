//! Task LC2 run (f2): llama.cpp's `POST /tokenize`, `/detokenize` and
//! `/apply-template`, answered against the Python conformance golden 040 and
//! the field rules of `basalt-live-main @ 0db0a4faa, serve/handler.py`
//! 1555-1581 (`_tokenize`, `_detokenize`, `_apply_template`) and 795-812 (the
//! `raw_model_optional` model resolution the three routes share with
//! `/v1/completions`).
//!
//! A [`FakeText`] stands where flowtilla-models' tokenizer and chat template
//! would be: ids are the text's UTF-8 bytes, `detokenize` refuses an id above
//! 255, and `render` names the messages, the tools and the reasoning effort it
//! was handed. It is set into the config through
//! [`TestServer::start_with`]'s `adjust` on the model's own [`ModelId`] - the
//! ids `start_with` assigns in order, `ModelId(1)`, `ModelId(2)`, ...
//!
//! Requests run in-process through axum's tower `oneshot`, as the other
//! `OpenAI` surface tests do. The three routes never generate, so no engine is
//! raised behind them.

#![allow(
    clippy::disallowed_types,
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::option_option,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::path::Path;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

use flowtilla_engine::generate::{document_frame, ChatMessage, ContentPart, ReasoningSpec, ToolSpec};
use flowtilla_router::api::ModelId;
use flowtilla_server::model_text::ModelText;
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

/// The shown model's `ModelId` on a server built by [`TestServer::start_with`]:
/// the ids are handed out in model order from 1, so the first model is `1`.
const FIRST: ModelId = ModelId(1);
/// The second configured model's id.
const SECOND: ModelId = ModelId(2);

/// The 503 a model with no [`ModelText`] answers the three routes with (the
/// integrator's decision, the ONE writer in `routes::util::port_not_loaded`).
fn no_port_body() -> Value {
    json!({"error": {"type": "server_error", "message": "the model's tokenizer is not loaded here"}})
}

// The fake tokenizer and chat template.

/// The fake text port: one token per byte, so a text and its ids are the same;
/// `detokenize` refuses an id the byte tokenizer has no token for (above 255);
/// `render` joins the messages' contents and names the tools and the reasoning
/// effort. The `tag` prefixes `detokenize` so a two-model test can tell whose
/// port answered. `parse_special` records the last `tokenize` ask (0 never,
/// 1 true, 2 false) so a test can read what the route handed the port.
struct FakeText {
    tag: String,
    parse_special: AtomicU8,
    /// The `response_format` of the last `render` ask: `None` before any
    /// render, else what the route handed the port (`Some(None)` for plain
    /// text).
    seen_format: Mutex<Option<Option<Value>>>,
}

impl FakeText {
    fn new() -> Arc<Self> {
        Self::tagged("")
    }

    fn tagged(tag: &str) -> Arc<Self> {
        Arc::new(Self {
            tag: tag.to_string(),
            parse_special: AtomicU8::new(0),
            seen_format: Mutex::new(None),
        })
    }

    /// The `response_format` the port was last rendered with, or `None` if
    /// it was never rendered at all.
    fn seen_format(&self) -> Option<Option<Value>> {
        self.seen_format.lock().expect("seen_format lock").clone()
    }

    /// The `parse_special` the port was last asked with, or `None` if it was
    /// never asked at all.
    fn parse_special(&self) -> Option<bool> {
        match self.parse_special.load(Ordering::Relaxed) {
            1 => Some(true),
            2 => Some(false),
            _ => None,
        }
    }
}

impl ModelText for FakeText {
    fn tokenize(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let code = if parse_special { 1 } else { 2 };
        self.parse_special.store(code, Ordering::Relaxed);
        text.as_bytes().iter().map(|byte| u32::from(*byte)).collect()
    }

    fn detokenize(&self, ids: &[u32]) -> Result<String, String> {
        let mut bytes = Vec::with_capacity(ids.len());
        for id in ids {
            let Ok(byte) = u8::try_from(*id) else {
                return Err(format!("token id {id} is outside the fake's vocabulary"));
            };
            bytes.push(byte);
        }
        Ok(format!("{}{}", self.tag, String::from_utf8_lossy(&bytes)))
    }

    fn render(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        reasoning: &ReasoningSpec,
        response_format: Option<&Value>,
    ) -> Result<String, String> {
        *self.seen_format.lock().expect("seen_format lock") = Some(response_format.cloned());
        let contents: Vec<String> = messages
            .iter()
            .map(|message| {
                message
                    .content
                    .iter()
                    .map(|part| match part {
                        ContentPart::Text(text) => text.clone(),
                        ContentPart::Image { url } | ContentPart::Video { url, .. } => url.clone(),
                        // A document is the text it expands to (TR2).
                        ContentPart::Document { name, text } => document_frame(name, text),
                    })
                    .collect()
            })
            .collect();
        let effort = reasoning.effort.as_deref().unwrap_or("none");
        Ok(format!(
            "{} tools={} effort={}",
            contents.join("\n"),
            tools.len(),
            effort
        ))
    }
}

// The rig.

fn load_json(rel: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../conformance")
        .join(rel);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("bad json in {}: {e}", path.display()))
}

/// A one-model server whose single model carries `port`.
async fn one_model(port: Arc<FakeText>) -> TestServer {
    TestServer::start_with(&["basalt"], Vec::new(), |cfg| {
        cfg.model_text.insert(FIRST, port);
    })
    .await
    .expect("the server starts")
}

/// The same, with no port on the model: the three routes answer 503.
async fn no_port() -> TestServer {
    TestServer::start_with(&["basalt"], Vec::new(), |_| {})
        .await
        .expect("the server starts")
}

// t1: golden 040.

/// Golden 040: `POST /tokenize {"content": "hello"}` is the byte tokenizer's
/// five ids - golden `040-tokenize.json`'s `{"tokens": [104, 101, 108, 108,
/// 111]}` exactly (`serve/handler.py:1562`). The scenario names no model, so
/// the one model's port answers it.
#[tokio::test]
async fn golden_040_tokenize_answers_the_bytes_of_the_content() {
    let server = one_model(FakeText::new()).await;
    let body = load_json("scenarios/040-tokenize.json")["steps"][0]["body"].clone();
    let (status, answer) = server.post("/tokenize", body).await;
    assert_eq!(status, 200, "{answer}");
    let want = load_json("golden/python/040-tokenize.json")["steps"][0]["body"].clone();
    assert_eq!(answer, want, "the tokenize answer against golden 040");
    assert_eq!(answer, json!({"tokens": [104, 101, 108, 108, 111]}));
}

// t2: tokenize's own 400s, and `parse_special` reaching the port.

/// `_tokenize` raises `content` first (1558-1559) and then `parse_special`
/// (1560-1561), each carried by the `invalid_request_error` 400 of 863-867; a
/// `parse_special` of `false` is handed to the port as `false`.
#[tokio::test]
async fn tokenize_refuses_a_non_string_content_and_a_non_bool_parse_special() {
    let port = FakeText::new();
    let server = one_model(Arc::clone(&port)).await;

    // A non-string content is the content 400, checked before `parse_special`.
    let (status, answer) = server
        .post("/tokenize", json!({"content": 7, "parse_special": "yes"}))
        .await;
    assert_eq!(status, 400, "{answer}");
    assert_eq!(answer["error"]["message"], "content: a string", "{answer}");
    assert_eq!(answer["error"]["type"], "invalid_request_error", "{answer}");

    // A well-formed content with a `parse_special` that is not a bool is the
    // `parse_special` 400.
    let (status, answer) = server
        .post("/tokenize", json!({"content": "hi", "parse_special": "yes"}))
        .await;
    assert_eq!(status, 400, "{answer}");
    assert_eq!(answer["error"]["message"], "parse_special: true or false", "{answer}");

    // `parse_special: false` reaches the port as `false`, not the default true.
    let (status, answer) = server
        .post("/tokenize", json!({"content": "hi", "parse_special": false}))
        .await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer, json!({"tokens": [104, 105]}));
    assert_eq!(port.parse_special(), Some(false), "the port saw parse_special false");
}

// t3: detokenize's list-of-ids check and the vocabulary error.

/// `_detokenize` reads a list of whole ids (1566-1568) - a bool, a float, a
/// negative or a non-number is the list's own 400 - and hands them to `decode`,
/// whose failure to find an id is the vocabulary 400 (1570-1572); an id past
/// what the port can hold is that same 400 before the port is asked.
#[tokio::test]
async fn detokenize_reads_the_ids_and_refuses_what_is_not_a_list_of_ids() {
    let server = one_model(FakeText::new()).await;

    // The whole ids come back as their text.
    let (status, answer) = server.post("/detokenize", json!({"tokens": [104, 105]})).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer, json!({"content": "hi"}));

    // Not a list of token ids: a bool, a float, a negative, a non-array.
    for bad in [json!([true]), json!([1.5]), json!([-1]), json!("x")] {
        let (status, answer) = server.post("/detokenize", json!({"tokens": bad})).await;
        assert_eq!(status, 400, "{bad}: {answer}");
        assert_eq!(
            answer["error"]["message"], "tokens: a list of token ids",
            "{bad}: {answer}"
        );
        assert_eq!(answer["error"]["type"], "invalid_request_error", "{bad}: {answer}");
    }

    // A whole id the model has no token for - past the byte tokenizer (300) or
    // past `u32::MAX` (4294967296) - is the vocabulary 400.
    for big in [json!([300]), json!([4_294_967_296_u64])] {
        let (status, answer) = server.post("/detokenize", json!({"tokens": big})).await;
        assert_eq!(status, 400, "{big}: {answer}");
        assert_eq!(
            answer["error"]["message"], "tokens: an id outside the model's vocabulary",
            "{big}: {answer}"
        );
    }
}

// t4: apply-template renders, and the messages 400.

/// `_apply_template` renders the template for the messages, the tools and the
/// reasoning ask (1579-1581): a `tool_choice` of `"none"` offers no tools to the
/// template, and a `reasoning_effort` is the effort it renders with. A
/// `messages` figure that is not a list is `openai_to_messages`' 400.
#[tokio::test]
async fn apply_template_renders_the_template_and_refuses_a_bad_messages_list() {
    let server = one_model(FakeText::new()).await;

    let body = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "f"}}],
        "tool_choice": "none",
        "reasoning_effort": "low",
    });
    let (status, answer) = server.post("/apply-template", body).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer, json!({"prompt": "hi tools=0 effort=low"}));

    // A `messages` that is not a list is `messages_of`' 400, before any render.
    let (status, answer) = server.post("/apply-template", json!({"messages": 7})).await;
    assert_eq!(status, 400, "{answer}");
    assert_eq!(
        answer["error"]["message"], "messages must be a list of objects",
        "{answer}"
    );
    assert_eq!(answer["error"]["type"], "invalid_request_error", "{answer}");
}

// t5: a model with no port answers 503.

/// A model whose tokenizer is not loaded answers each of the three routes with
/// the 503 `server_error` body (the integrator's decision). The port check runs
/// after the model resolves and before the route reads its field, so even an
/// empty body reaches the 503.
#[tokio::test]
async fn a_model_without_a_tokenizer_answers_the_three_routes_503() {
    let server = no_port().await;
    for path in ["/tokenize", "/detokenize", "/apply-template"] {
        let (status, answer) = server.post(path, json!({})).await;
        assert_eq!(status, 503, "{path}: {answer}");
        assert_eq!(answer, no_port_body(), "{path}: the missing-port 503");
    }
}

// t6: the shared model rule reaches the SHOWN model's port.

/// The three text routes are `raw_model_optional` (`serve/handler.py:798-801`),
/// so on a two-model server a request that names no model is served by the
/// SHOWN one's port - the shown (first) model answers, the other never does.
#[tokio::test]
async fn a_text_route_that_names_no_model_goes_to_the_shown_models_port() {
    let shown = FakeText::tagged("A:");
    let other = FakeText::tagged("B:");
    let server = TestServer::start_with(&["A", "B"], Vec::new(), |cfg| {
        cfg.model_text.insert(FIRST, Arc::clone(&shown) as Arc<dyn ModelText>);
        cfg.model_text.insert(SECOND, other as Arc<dyn ModelText>);
    })
    .await
    .expect("the server starts");
    let (status, answer) = server.post("/detokenize", json!({"tokens": [104, 105]})).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer, json!({"content": "A:hi"}), "the shown model's port answers");
}

// t7: `response_format` on `/apply-template`, against the golden corpus
// `tools/text_route_format_fixtures.py` generates: a bad format is the 400
// `invalid_request_error` with Python's text (the bad `tool_choice` first,
// where the request holds both), and a good one reaches `ModelText::render`.

/// The text-route format corpus, read from the server crate's test data.
fn text_route_format_corpus() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/text_route_format/corpus.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("bad json in {}: {e}", path.display()))
}

#[tokio::test]
async fn apply_template_checks_the_response_format() {
    let port = FakeText::new();
    let server = one_model(Arc::clone(&port)).await;
    let corpus = text_route_format_corpus();
    for row in corpus["refusals"].as_array().expect("refusals") {
        if row["route"].as_str() != Some("apply-template") {
            continue;
        }
        let name = row["name"].as_str().unwrap_or("<unnamed>");
        // `apply_template_bad_effort_alone` is refused by the Mistral 5
        // template itself (`render_spans`: `medium` is not in its `EFFORTS`),
        // not by request translation; `FakeText` is no Mistral 5 template, so
        // it renders the effort instead of refusing it.
        if name == "apply_template_bad_effort_alone" {
            continue;
        }
        let (status, answer) = server.post("/apply-template", row["request"].clone()).await;
        assert_eq!(status, 400, "{name}: {answer}");
        assert_eq!(answer["error"]["type"], "invalid_request_error", "{name}: {answer}");
        assert_eq!(answer["error"]["message"], row["error"], "{name}: {answer}");
    }
    for row in corpus["prompts"].as_array().expect("prompts") {
        if row["route"].as_str() != Some("apply-template") {
            continue;
        }
        let name = row["name"].as_str().unwrap_or("<unnamed>");
        let (status, answer) = server.post("/apply-template", row["request"].clone()).await;
        assert_eq!(status, 200, "{name}: {answer}");
        assert_eq!(
            port.seen_format(),
            Some(Some(row["response_format"].clone())),
            "{name}: the format reaches `ModelText::render`"
        );
    }
}
