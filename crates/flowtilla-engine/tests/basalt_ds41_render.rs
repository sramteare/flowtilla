#![allow(clippy::unwrap_used, clippy::expect_used)]
#![allow(dead_code)]
//! The DeepSeek-V4.1 render goldens (lane E): the corpus of
//! `lane-e/ds41-render-a` 4bdd579 (`tools/deepseek41_render_fixtures.py` over
//! the Python reference) replayed through the production `DeepSeek41` render
//! arm (`flowtilla_engine::basalt::render::deepseek41`).
//!
//! The corpus records what Python's `Service.prepare` text path does with each
//! route request (basalt @ 0db0a4faa, serve/service.py 1472-1505). The replay
//! builds the `GenRequest` a route's translation lands on for the cases one
//! user text turn carries whole; the rest are counted as skipped. The ids are
//! the real pack's (`joyai-llm` over the DeepSeek pack) and are not asserted
//! here - the stand-in byte-per-char tokenizer would only re-prove the encode
//! path, which `basalt_le4_render.rs`'s pack-gated ids test already pins.

use flowtilla_engine::basalt::render::{deepseek41, render};
use flowtilla_engine::generate::{ChatMessage, ContentPart, GenRequest, Prompt, ReasoningSpec, Role};
use flowtilla_models::bpe::Bpe;
use flowtilla_models::deepseek41_dialect;
use serde_json::{json, Value};

#[path = "data/basalt_le4/render_models.rs"]
mod render_models;

use render_models::fake_bpe;

/// The corpus, relative to this crate's directory (the tests run with the
/// package root as the working directory).
const CORPUS: &str = "tests/data/basalt_deepseek41/render_corpus.json";

/// The stand-in engine's context the fixtures used (the smallest that keeps
/// `prepare` on the text path: serve/service.py 1522, 1492-1496).
const MAX_CONTEXT: u32 = 262_144;

/// The cases the replay does not drive, by name suffix (the
/// `basalt_qwen_chat_binary.rs` `KNOWN_GAPS` pattern): the `no_effort_no_switch`
/// class is the plain request rendered by a service whose DEFAULT reasoning
/// effort the corpus names per case (`--reasoning-effort`, serve/service.py);
/// this replay builds the `GenRequest` directly, and the server's default effort
/// is the API's to fill (the engine seam's word: `RenderModel.effort_level`'s
/// doc), so the plain request renders with the encoder's own default here and
/// differs from the golden by design.
const KNOWN_GAP_SUFFIX: &str = "no_effort_no_switch";

/// Every case of the corpus, in the file's order.
fn corpus_cases() -> Vec<Value> {
    let text = std::fs::read_to_string(CORPUS).unwrap_or_else(|e| panic!("read {CORPUS}: {e}"));
    let corpus: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{CORPUS}: {e}"));
    corpus
        .get("cases")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_else(|| panic!("{CORPUS}: no cases"))
}

/// The case's request as the one-user-turn `GenRequest` its translation lands
/// on, or `None` when the case carries more than that turn: a system field,
/// tools, a Responses `reasoning` object, template kwargs, a budget word this
/// replay does not carry, several messages, a non-text or non-user turn, a
/// `tool_choice` that forces a call, or an effort spelling the frontend
/// normalizes before the seam.
#[allow(clippy::too_many_lines)]
fn request_from(case: &Value) -> Option<GenRequest> {
    let request = case.get("request")?.as_object()?;
    for key in [
        "system",
        "tools",
        "reasoning",
        "chat_template_kwargs",
        "input",
        "instructions",
        "prompt",
        "thinking_budget_tokens",
        "reasoning_budget_tokens",
    ] {
        if request.contains_key(key) {
            return None;
        }
    }
    let messages = request.get("messages")?.as_array()?;
    if messages.len() != 1 {
        return None;
    }
    let msg = &messages[0];
    if msg.get("role")?.as_str()? != "user" {
        return None;
    }
    let content = msg.get("content")?.as_str()?;
    match request.get("tool_choice") {
        None => {}
        Some(v) if v.is_null() => {}
        Some(v) if v.as_str().is_some_and(|s| s == "auto" || s == "none") => {}
        _ => return None,
    }
    let mut thinking = true;
    let mut effort = match request.get("reasoning_effort") {
        None => None,
        Some(v) => Some(v.as_str()?.to_string()),
    };
    // Anthropic's output_config effort (the frontend EFFORT spellings): the
    // off words turn thinking off without a level; xhigh and maximum are the
    // frontend's max; the rest ride as the request's own.
    let output_effort = request
        .get("output_config")
        .and_then(|config| config.get("effort"))
        .and_then(|v| {
            v.as_str()
                .map(str::to_string)
                .or_else(|| v.as_i64().map(|n| n.to_string()))
        });
    if effort.is_none() {
        match output_effort.as_deref() {
            Some("none" | "off" | "disabled" | "false" | "no_think") => thinking = false,
            Some("xhigh" | "maximum") => effort = Some("max".to_string()),
            Some(other) => effort = Some(other.to_string()),
            None => {}
        }
    }
    // The levels the dialect's EFFORTS and the encoder take as they are; a
    // frontend spelling (xhigh, maximum, none, ...) never reaches this seam.
    if let Some(e) = &effort {
        let admitted = matches!(e.as_str(), "low" | "medium" | "high" | "max" | "minimal")
            || (e.bytes().all(|b| b.is_ascii_digit()) && e.parse::<i64>().is_ok_and(|n| (1..=100).contains(&n)));
        if !admitted {
            return None;
        }
    }
    if let Some(thinking_req) = request.get("thinking") {
        match thinking_req.get("type").and_then(Value::as_str) {
            Some("enabled") => {}
            Some("disabled") => thinking = false,
            _ => return None,
        }
        // Anthropic's budget_tokens as a level (frontend.py budget_effort):
        // up to 2048 low, up to 8192 medium, else high.
        if effort.is_none() {
            effort = thinking_req.get("budget_tokens").and_then(Value::as_i64).map(|budget| {
                if budget <= 2048 {
                    "low"
                } else if budget <= 8192 {
                    "medium"
                } else {
                    "high"
                }
                .to_string()
            });
        }
    }
    if request.get("enable_thinking").and_then(Value::as_bool) == Some(false) {
        thinking = false;
    }
    // The max-tokens word each route reads (the handler's
    // `_checked_max_tokens`): openai max_completion_tokens over max_tokens,
    // anthropic max_tokens alone, responses max_output_tokens.
    let route = case.get("route").and_then(Value::as_str).unwrap_or_default();
    let max_keys: &[&str] = match route {
        "openai" => &["max_completion_tokens", "max_tokens"],
        "anthropic" => &["max_tokens"],
        "responses" => &["max_output_tokens"],
        _ => &[],
    };
    let max_new = max_keys
        .iter()
        .find_map(|key| request.get(*key))
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or(0);
    let mut req = GenRequest::new(
        Prompt::Messages(vec![ChatMessage::new(
            Role::User,
            vec![ContentPart::Text(content.to_string())],
        )]),
        max_new,
    );
    req.reasoning = ReasoningSpec {
        thinking,
        effort,
        ..ReasoningSpec::default()
    };
    Some(req)
}

/// The replayable subset: every case whose request is one user text turn
/// renders to the corpus' body, tail, text, plain spans, cuts, clip and
/// settled `max_new`.
#[test]
fn render_matches_the_deepseek41_render_corpus() {
    let cases = corpus_cases();
    let tok: &'static Bpe = Box::leak(Box::new(fake_bpe()));
    let model = deepseek41::render_model(tok);
    let mut checked = 0usize;
    let mut skipped = 0usize;
    let mut refused = 0usize;
    let mut plain_skipped = 0usize;
    let mut gaps = 0usize;
    for case in &cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        if case.get("refused").is_some() {
            refused += 1;
            continue;
        }
        if name.ends_with(KNOWN_GAP_SUFFIX) {
            gaps += 1;
            continue;
        }
        let Some(req) = request_from(case) else {
            skipped += 1;
            continue;
        };
        let (prompt, max_new) =
            render(&model, &req, MAX_CONTEXT).unwrap_or_else(|e| panic!("{name}: render refused: {e}"));
        assert_eq!(
            prompt.body,
            case["body"].as_str().unwrap_or_default(),
            "{name}: body differs from the corpus"
        );
        assert_eq!(
            prompt.tail,
            case["tail"].as_str().unwrap_or_default(),
            "{name}: tail differs from the corpus"
        );
        let mut text = prompt.body.clone();
        text.push_str(&prompt.tail);
        assert_eq!(
            text,
            case["text"].as_str().unwrap_or_default(),
            "{name}: text differs from the corpus"
        );
        // The stand-in tokenizer's control literals are not the pack's: a
        // case whose Python render marked literals carries plain spans this
        // replay cannot reproduce - its body still has to match (the marks
        // never survive the render), so the spans are counted and left to the
        // pack-gated ids test.
        if case["plain"].as_array().is_some_and(|plain| !plain.is_empty()) {
            plain_skipped += 1;
        } else {
            assert!(
                prompt.plain.is_empty(),
                "{name}: the stand-in marked literals Python left plain"
            );
            assert!(prompt.cuts.is_empty(), "{name}: the DeepSeek render has no cuts");
        }
        assert_eq!(
            prompt.clip,
            case["clip"].as_bool().unwrap_or(false),
            "{name}: clip differs from the corpus"
        );
        assert_eq!(
            u64::from(max_new),
            case["max_new"].as_u64().unwrap_or(u64::MAX),
            "{name}: the settled max_new differs from the corpus"
        );
        checked += 1;
    }
    println!(
        "render_matches_the_deepseek41_render_corpus: checked {checked}, plain_skipped {plain_skipped}, gaps {gaps}, skipped {skipped}, refused {refused}, of {}",
        cases.len()
    );
    assert!(checked >= 1, "the replayable subset is not empty");
}

/// The effort hook is the identity for names and ints (deepseek41.py
/// 244-245), the digits ride the encoder's `int`, and the model carries the
/// dialect's values and caps.
#[test]
fn the_effort_hook_is_the_identity_and_the_model_carries_the_dialect_values() {
    let tok: &'static Bpe = Box::leak(Box::new(fake_bpe()));
    let model = deepseek41::render_model(tok);
    for level in ["low", "medium", "high", "max", "minimal", "none", "1", "50", "100", "x"] {
        assert_eq!(
            (model.effort_level)(level).expect("the identity never refuses"),
            level,
            "the effort hook is the identity"
        );
    }
    assert_eq!(
        deepseek41::effort_value("75"),
        json!(75),
        "a run of digits is the encoder's int"
    );
    assert_eq!(deepseek41::effort_value("high"), json!("high"), "a name stays a name");
    assert_eq!(model.no_think_lead, deepseek41_dialect::CALLS_GAP, "the no-think lead");
    assert_eq!(
        (model.forced_opening)(Some("Bash")),
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"Bash\">\n",
        "the forced opening (deepseek41.py 271-273)"
    );
    assert!(model.minimal_off, "the base minimal_effort = False");
    assert!(!model.fit_max_tokens, "Python's default");
    assert!(
        model
            .literal_tags
            .iter()
            .any(|(tag, mark)| tag == "｜DSML｜" && *mark == deepseek41_dialect::DSML_MARK),
        "the DSML token is the dialect's literal tag (deepseek41.py 267-269)"
    );
    assert_eq!(
        Value::Object(deepseek41::caps_json()),
        json!({
            "supports_tool_calls": true,
            "supports_parallel_tool_calls": true,
            "supports_reasoning_effort": true,
            "supports_system_role": true,
            "supports_preserve_reasoning": true
        }),
        "Python's DeepSeek caps (deepseek41.py 241-242)"
    );
}
