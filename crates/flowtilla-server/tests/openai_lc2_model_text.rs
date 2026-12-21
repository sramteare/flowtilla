//! Task LC2 run (f1): the per-model text port `ServerConfig` carries -
//! [`ModelText`], the tokenizer and chat template the coming `/tokenize`,
//! `/detokenize` and `/apply-template` routes read (Python `serve/handler.py`
//! 1555-1581 `_tokenize`, `_detokenize` and `_apply_template`, basalt-live-main
//! @ 0db0a4faa, which read `svc.tok.encode`, `svc.tok.decode` and
//! `svc.render_text`).
//!
//! A [`ByteTok`] stands where flowtilla-models' tokenizer would be: one token
//! per byte, so a text and its token ids are the same thing. LC5 wires the real
//! port; the routes are the next run's.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use std::sync::Arc;

use flowtilla_engine::generate::{ChatMessage, ReasoningSpec, ToolSpec};
use flowtilla_router::api::ModelId;
use flowtilla_server::model_text::ModelText;
use flowtilla_server::routes::ServerConfig;

/// The fake model text: a byte is a token, so the tokenizer is the identity on
/// bytes and the template renders a line that names what it was handed.
#[derive(Debug)]
struct ByteTok;

impl ModelText for ByteTok {
    fn tokenize(&self, text: &str, _parse_special: bool) -> Vec<u32> {
        text.as_bytes().iter().map(|byte| u32::from(*byte)).collect()
    }

    fn detokenize(&self, ids: &[u32]) -> Result<String, String> {
        let mut bytes = Vec::with_capacity(ids.len());
        for id in ids {
            let Ok(byte) = u8::try_from(*id) else {
                return Err(format!("token id {id} is outside the model's vocabulary"));
            };
            bytes.push(byte);
        }
        String::from_utf8(bytes).map_err(|e| format!("the ids are no text: {e}"))
    }

    fn render(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        reasoning: &ReasoningSpec,
        _response_format: Option<&serde_json::Value>,
    ) -> Result<String, String> {
        Ok(format!(
            "{} messages, {} tools, effort {:?}",
            messages.len(),
            tools.len(),
            reasoning.effort
        ))
    }
}

#[test]
fn an_unwired_server_config_holds_no_model_text() {
    // The port is empty until LC5 fills it from flowtilla-models: every model
    // then answers the three text routes 503.
    let cfg = ServerConfig::default();
    assert!(cfg.model_text.is_empty(), "the default config wires no tokenizer");
}

#[test]
fn a_server_config_holds_one_port_per_model() {
    let mut cfg = ServerConfig::default();
    cfg.model_text.insert(ModelId(1), Arc::new(ByteTok));
    cfg.model_text.insert(ModelId(2), Arc::new(ByteTok));
    assert_eq!(cfg.model_text.len(), 2, "each model carries its own port");
    assert!(cfg.model_text.contains_key(&ModelId(1)));
    assert!(!cfg.model_text.contains_key(&ModelId(3)));
}

#[test]
fn the_port_reads_the_text_the_route_hands_it_as_its_token_ids() {
    // /tokenize's read (`serve/handler.py` 1562 `svc.tok.encode(content,
    // parse_special=parse)`): "hello" is its own five bytes here.
    let mut cfg = ServerConfig::default();
    cfg.model_text.insert(ModelId(7), Arc::new(ByteTok));
    let port: &dyn ModelText = cfg.model_text[&ModelId(7)].as_ref();
    assert_eq!(port.tokenize("hello", true), vec![104, 101, 108, 108, 111]);
    assert_eq!(port.tokenize("hello", false), vec![104, 101, 108, 108, 111]);
}

#[test]
fn the_port_gives_the_ids_back_as_text_and_refuses_one_it_lacks() {
    // /detokenize's read (1572-1575): the text of the ids, and the Python's
    // "an id outside the model's vocabulary" where its `decode` raises.
    let port = ByteTok;
    assert_eq!(
        port.detokenize(&[104, 101, 108, 108, 111]).expect("bytes are text"),
        "hello"
    );
    let outside = port.detokenize(&[3_000]).expect_err("3000 is no byte token");
    assert!(outside.contains("outside the model's vocabulary"), "{outside}");
}

#[test]
fn the_port_renders_the_ask_it_was_handed() {
    // /apply-template's read (1581 `svc.render_text(messages, tools,
    // thinking_kwargs(kw))`): the messages, the tools and the reasoning ask go
    // in, the prompt text comes out.
    let port = ByteTok;
    let prompt = port
        .render(&[], &[], &ReasoningSpec::default(), None)
        .expect("the fake template never refuses");
    assert_eq!(prompt, "0 messages, 0 tools, effort None");
}
