//! The request's JSON response format into the Mistral 5 prompt, against the
//! golden corpus `tools/response_format_fixtures.py` generates from the
//! Python reference: `render_text` with the Mistral 5 render model and
//! `req.response_format` set from the row's reduced `chat_format` renders the
//! row's `mistral5_prompt`. Every other family's render ignores the format,
//! so its body is identical with and without one.
//!
//! The corpus is `tests/data/mistral5/response_format_corpus.json`; never
//! edit it by hand.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::basalt::render::{render_text, RenderModel};
use flowtilla_engine::generate::{ChatMessage, ContentPart, GenRequest, Prompt, Role};
use flowtilla_families::deepseek41::engines::basalt as deepseek41_basalt;
use flowtilla_families::gemma4::engines::basalt as gemma4_basalt;
use flowtilla_families::mistral5::engines::basalt as mistral5_basalt;
use flowtilla_families::museglimmer::engines::basalt as museglimmer_basalt;
use flowtilla_families::qwen::engines::basalt as qwen_basalt;
use flowtilla_families::qwen4::engines::basalt as qwen4_basalt;
use flowtilla_models::bpe::Bpe;
use serde_json::{json, Value};

#[path = "../../flowtilla-engine/tests/data/basalt_le4/render_models.rs"]
mod render_models;

use render_models::fake_bpe;

const _: fn(&str) -> Result<String, String> = render_models::base_effort;
const _: fn(Option<&str>) -> String = render_models::qwen_forced_opening;

fn tok() -> &'static Bpe {
    Box::leak(Box::new(fake_bpe()))
}

/// The chat-shaped format reduced to what `render_format` keeps.
fn reduced(chat_format: &Value) -> Option<Value> {
    match chat_format.get("type").and_then(Value::as_str) {
        Some("json_object") => Some(json!({"type": "json_object"})),
        Some("json_schema") => Some(json!({
            "type": "json_schema",
            "json_schema": {"schema": chat_format["json_schema"]["schema"].clone()},
        })),
        _ => None,
    }
}

fn request() -> GenRequest {
    let message = ChatMessage::new(Role::User, vec![ContentPart::Text("Give me JSON.".to_string())]);
    GenRequest::new(Prompt::Messages(vec![message]), 16)
}

fn corpus() -> Value {
    serde_json::from_str(include_str!("data/mistral5/response_format_corpus.json")).expect("the corpus is JSON")
}

#[test]
fn mistral5_renders_each_row_prompt() {
    let data = corpus();
    let cases = data["cases"].as_array().expect("the corpus holds cases");
    assert!(!cases.is_empty(), "the corpus holds cases");
    let model = mistral5_basalt::render_model(tok());
    for case in cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        assert_eq!(
            case["base_kwargs"],
            json!({}),
            "{name}: the base dialect states no schema"
        );
        let mut req = request();
        req.response_format = reduced(&case["chat_format"]);
        let (rendered, _) = render_text(&model, &req, 4096).unwrap_or_else(|e| panic!("{name}: render refused: {e}"));
        assert_eq!(
            rendered.body,
            case["mistral5_prompt"].as_str().unwrap_or_default(),
            "{name}: the body is the corpus' Mistral 5 prompt"
        );
    }
}

/// The Jinja families' stand-in template: each message's role and content.
const SRC: &str = "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}";

#[test]
fn other_families_ignore_the_response_format() {
    let tok = tok();
    let models: Vec<(&str, RenderModel)> = vec![
        ("deepseek41", deepseek41_basalt::render_model(tok)),
        ("qwen4", qwen4_basalt::render_model(tok)),
        (
            "gemma4",
            gemma4_basalt::render_model(tok, SRC).expect("the template compiles"),
        ),
        (
            "museglimmer",
            museglimmer_basalt::render_model(tok, SRC).expect("the template compiles"),
        ),
        (
            "qwen",
            qwen_basalt::render_model(tok, SRC).expect("the template compiles"),
        ),
    ];
    let data = corpus();
    let cases = data["cases"].as_array().expect("the corpus holds cases");
    let schema_case = cases
        .iter()
        .find(|case| case["name"] == "chat_json_schema")
        .expect("the corpus holds the chat json_schema row");
    let format = reduced(&schema_case["chat_format"]).expect("the row carries a format");
    for (name, model) in &models {
        let mut with_format = request();
        with_format.response_format = Some(format.clone());
        let (with_body, _) = render_text(model, &with_format, 4096)
            .unwrap_or_else(|e| panic!("{name}: render with a format refused: {e}"));
        let (without_body, _) =
            render_text(model, &request(), 4096).unwrap_or_else(|e| panic!("{name}: plain render refused: {e}"));
        assert_eq!(
            with_body.body, without_body.body,
            "{name}: the body is identical with and without a response format"
        );
    }
}
