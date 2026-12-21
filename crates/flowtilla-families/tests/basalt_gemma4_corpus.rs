#![allow(clippy::unwrap_used, clippy::expect_used)]
#![allow(dead_code)]
//! The Gemma 4 render goldens: the corpus of `tools/gemma4_fixtures.py`
//! over the Basalt v0.10.0 @ a4cfc94 reference (`serve/models/gemma4.py`,
//! `tests/data/gemma4/render_corpus.json`), replayed through the model's
//! own renderer (`model.renderer.render`, delegating to the production
//! Gemma 4 render arm `flowtilla_families::gemma4::engines::basalt::render`)
//! over the checked-in llama.cpp template and the byte-per-char stand-in
//! tokenizer (`render_models::fake_bpe`, as `basalt_gemma4_render.rs` uses
//! it).
//!
//! The corpus records only the final text (or the error) the Python side
//! produced: `template_args` (the server's `minimal_off` + `effort_level` +
//! `template_kwargs`) and then the `_Renderer`, with
//! `mark_think_literals` / `unmark_think_literals` around the render exactly
//! as `ServicePrompt.render_text` does for a non-segmented template - the
//! Rust arm does the same marking, so the Python side must too. The replay
//! builds the model with the families crate's Gemma 4 `render_model` and overrides
//! `literal_tags` with `dialect::literal_tags` over the corpus'
//! `controls` (the dialect's own tokens; the stand-in tokenizer carries
//! other control tokens), and derives thinking / preserve from the case's
//! `kwargs_after`. Every case renders with `add_generation_prompt = true`:
//! the server always does (Python `ServicePrompt` hard-codes it, and so
//! does the Rust Gemma 4 arm), so the corpus carries no
//! `add_generation_prompt = false` case.
//!
//! A case the reference raised records the error as `{"type", "message"}`.
//! Only a `ValueError` - raised by the dialect's own code - is compared by
//! message, and by the 400 `invalid_request_error` exactly as
//! `basalt_museglimmer_render.rs`'s `check_refusal` does. No current render
//! case raises `ValueError`, so the exact-message branch is there for future
//! cases. Any other type
//! is a template runtime error (for example `TypeError` or
//! `UndefinedError` from jinja2): its message is the template engine's
//! wording, not the port's, so for those only the refusal itself is
//! required, never the message. The Rust arm classifies such template
//! errors as `TemplateError::Template`, i.e. a 500 `server_error`
//! (`flowtilla_families::gemma4::engines::basalt`), not a 400, so a 400
//! `invalid_request_error` or a 500 `server_error` refusal both satisfy
//! it; requiring the 400 would fail the one such case in the corpus.

use flowtilla_engine::basalt::render::RenderModel;
use flowtilla_engine::family::RenderInput;
use flowtilla_engine::outcome::EngineError;
use flowtilla_families::gemma4::dialect;
use flowtilla_families::gemma4::engines::basalt as gemma4_basalt;
use flowtilla_models::bpe::Bpe;
use serde_json::Value;

#[path = "../../flowtilla-engine/tests/data/basalt_le4/render_models.rs"]
mod render_models;

use render_models::fake_bpe;

/// The corpus, relative to this crate's directory (the tests run with the
/// package root as the working directory).
const CORPUS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../flowtilla-engine/tests/data/gemma4/render_corpus.json"
);

type Rendered = (String, Vec<(usize, usize)>, Vec<usize>);

fn corpus() -> Value {
    let text = std::fs::read_to_string(CORPUS).unwrap_or_else(|e| panic!("read {CORPUS}: {e}"));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{CORPUS}: {e}"))
}

fn corpus_model(corpus: &Value) -> RenderModel {
    let source = corpus["template"].as_str().expect("the corpus carries the template");
    let tok: &'static Bpe = Box::leak(Box::new(fake_bpe()));
    let mut model = gemma4_basalt::render_model(tok, source).expect("the corpus' template compiles");
    let controls: Vec<&str> = corpus["controls"]
        .as_array()
        .expect("the corpus carries the controls")
        .iter()
        .map(|v| v.as_str().expect("a control is a string"))
        .collect();
    model.literal_tags = dialect::literal_tags(&controls);
    model
}

/// (thinking, preserve) from the case's `kwargs_after` - the kwargs after
/// `template_args`: thinking is on unless `enable_thinking` is false, and
/// preserve is the `preserve_thinking` the dialect's rename left.
fn case_inputs(case: &Value) -> (bool, Option<bool>) {
    let kwargs_after = &case["kwargs_after"];
    let thinking = kwargs_after.get("enable_thinking").and_then(Value::as_bool) != Some(false);
    let preserve = kwargs_after.get("preserve_thinking").and_then(Value::as_bool);
    (thinking, preserve)
}

fn first_difference(golden: &str, got: &str) -> String {
    match golden.bytes().zip(got.bytes()).position(|(a, b)| a != b) {
        Some(at) => format!("first differing byte at {at}"),
        None if golden.len() == got.len() => "identical".to_string(),
        None => format!("one is a prefix of the other ({} vs {} bytes)", golden.len(), got.len()),
    }
}

/// The arm's answer to a case the reference raised. The message is
/// compared exactly - with the 400 `invalid_request_error` - only when
/// the golden error's `type` is `ValueError` (the dialect's own code);
/// for any other type - a template runtime error such as `TypeError`
/// or `UndefinedError`, whose wording is jinja2's, not minijinja's -
/// only the refusal itself is required (a 400 `invalid_request_error`
/// or the 500 `server_error` the Rust arm gives a template error),
/// never the message.
fn check_refusal(name: &str, error: &Value, result: &Result<Rendered, EngineError>, mismatches: &mut Vec<String>) {
    match result {
        Ok(_) => mismatches.push(format!(
            "{name}: the reference raised {:?} ({:?}), the render answered Ok",
            error["type"], error["message"]
        )),
        Err(EngineError::Failed { status, kind, message }) => {
            if error["type"].as_str() == Some("ValueError") {
                if status != &Some(400) || kind != "invalid_request_error" {
                    mismatches.push(format!(
                        "{name}: the refusal is {status:?} {kind:?}, not the 400 invalid_request_error"
                    ));
                }
                let golden = error["message"].as_str().unwrap_or_default();
                if message != golden {
                    mismatches.push(format!(
                        "{name}: the refusal's message differs: {} vs {golden:?}",
                        first_difference(golden, message)
                    ));
                }
            } else if !matches!(
                (status, kind.as_str()),
                (Some(400), "invalid_request_error") | (Some(500), "server_error")
            ) {
                mismatches.push(format!(
                    "{name}: the refusal is {status:?} {kind:?}, not a 400 invalid_request_error or a 500 server_error"
                ));
            }
        }
        Err(other) => mismatches.push(format!(
            "{name}: the reference raised {:?} ({:?}), the render answered {other:?}",
            error["type"], error["message"]
        )),
    }
}

#[test]
fn render_matches_the_gemma4_render_corpus() {
    let corpus = corpus();
    let cases = corpus["cases"].as_array().expect("the corpus has cases");
    let model = corpus_model(&corpus);
    assert_eq!(
        model.renderer.source(),
        corpus["template"].as_str().expect("the corpus carries the template"),
        "the model's renderer carries the corpus' template"
    );
    assert_eq!(
        model.renderer.media().video_pad,
        gemma4_basalt::media().video_pad,
        "the model's renderer carries the Gemma 4 family's media values"
    );
    let mut checked = 0usize;
    let mut mismatches: Vec<String> = Vec::new();
    for case in cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        let (thinking, preserve) = case_inputs(case);
        let tools = case.get("tools").filter(|v| !v.is_null()).cloned();
        let result: Result<Rendered, EngineError> = model.renderer.render(
            &model,
            &RenderInput {
                messages: &case["messages"],
                tools: tools.as_ref(),
                thinking,
                effort: None,
                preserve,
                response_format: None,
            },
        );
        checked += 1;
        if let Some(error) = case.get("error") {
            check_refusal(name, error, &result, &mut mismatches);
            continue;
        }
        match result {
            Ok((body, _, _)) => {
                let golden = case["text"].as_str().unwrap_or_default();
                if body != golden {
                    mismatches.push(format!(
                        "{name}: the body differs from the corpus ({}), {} vs {} bytes",
                        first_difference(golden, &body),
                        body.len(),
                        golden.len()
                    ));
                }
            }
            Err(err) => mismatches.push(format!("{name}: the render refused: {err}")),
        }
    }
    assert!(!cases.is_empty(), "the corpus carries no cases");
    assert_eq!(cases.len(), 21, "the corpus holds 21 cases");
    assert_eq!(checked, cases.len(), "every corpus case is accounted for");
    assert!(
        mismatches.is_empty(),
        "{} corpus case(s) differ from the golden:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
}
