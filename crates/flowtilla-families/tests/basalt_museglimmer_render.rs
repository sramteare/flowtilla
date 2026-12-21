#![allow(clippy::unwrap_used, clippy::expect_used)]
#![allow(dead_code)]
//! The Muse Glimmer render goldens (`P4a`): the corpus of
//! `tools/museglimmer_fixtures.py` over the Basalt v0.10.0 @ a4cfc94
//! reference (`tests/data/museglimmer/render_corpus.json`), replayed through
//! the production Muse Glimmer render arm
//! (`flowtilla_families::museglimmer::engines::basalt`), plus three end-to-end
//! renders through `render::render`.
//!
//! The corpus records what the Python reference's `ServicePrompt.render_text`
//! (basalt @ v0.10.0, `serve/service_prompt.py` 114-145) does with each case:
//! the rendered prompt, the plain spans where special-token text stays plain
//! (UTF-8 byte offsets, `plain_bytes`), the cuts, or the error it raised. The
//! replay builds the `RenderModel` with the families crate's Muse Glimmer
//! `render_model` over the corpus' template and the byte-per-char stand-in tokenizer
//! (`render_models::fake_bpe`, as `basalt_ds41_render.rs` uses it), but
//! OVERRIDES `literal_tags` with `dialect::literal_tags` over the
//! corpus' `controls` - the generator's `self.literals` are the real pack's
//! control literals, and the stand-in tokenizer carries other control tokens.
//! Per case the arm's inputs are derived the way `render.rs`'s `render_text`
//! lands them from a request: thinking from the case's `enable_thinking`, the
//! effort through `minimal_off` (minimal is thinking off, no effort) and then
//! the model's `effort_level`, and today the case's `current_date` (the clock
//! case's `clock`). The corpus replay calls `museglimmer::render` directly
//! with that fixed today, over a template compiled from the model's own
//! renderer source (`corpus_template`), not `model.renderer.render`: the
//! renderer's `render` hard-codes `utc_today()` and `RenderInput` carries no
//! date, so rendering through the model would stamp every case with the run
//! day instead of its golden `current_date` - every successful case differs
//! at the date, not just `clock_today` - and the replay would be
//! non-deterministic. The renderer's source and media values are asserted
//! against the family's below, so a `render_model` building the wrong
//! renderer is still caught.

use flowtilla_engine::basalt::render::{render, RenderModel};
use flowtilla_engine::generate::{ChatMessage, ContentPart, GenRequest, Prompt, Role, ToolSpec};
use flowtilla_engine::outcome::EngineError;
use flowtilla_families::museglimmer::dialect;
use flowtilla_families::museglimmer::engines::basalt as glimmer_basalt;
use flowtilla_families::museglimmer::engines::basalt as museglimmer;
use flowtilla_models::bpe::Bpe;
use serde_json::{json, Value};

#[path = "../../flowtilla-engine/tests/data/basalt_le4/render_models.rs"]
mod render_models;

use render_models::fake_bpe;

/// The corpus, relative to this crate's directory (the tests run with the
/// package root as the working directory).
const CORPUS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../flowtilla-engine/tests/data/museglimmer/render_corpus.json"
);

/// The arm's answer: the rendered text, the plain spans (UTF-8 byte offsets)
/// and the cuts - `museglimmer::render`'s `Rendered`, spelled out here.
type Rendered = (String, Vec<(usize, usize)>, Vec<usize>);

/// The stand-in engine's context the e2e renders plan with (the smallest that
/// keeps `prepare` on the text path: serve/service.py 1522, 1492-1496).
const MAX_CONTEXT: u32 = 262_144;

/// The cases this port does not carry (name + reason), pinned by
/// `render_matches_the_museglimmer_render_corpus`: the port's output for a
/// listed case must DIFFER from the golden, or the entry comes out.
const RUST_DIFFERS: [(&str, &str); 1] = [(
    "continued_reply",
    "the continued-reply case (the last message is an assistant turn) is not ported for any \
         dialect in render.rs: Python's `continued_reply` (serve/service_prompt.py 20-33) drops \
         the trailing assistant prefill and appends it after the prompt as plain text, so the \
         port renders the assistant turn inside the prompt and answers a different body",
)];

/// The corpus as parsed.
fn corpus() -> Value {
    let text = std::fs::read_to_string(CORPUS).unwrap_or_else(|e| panic!("read {CORPUS}: {e}"));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{CORPUS}: {e}"))
}

/// The model the corpus renders with: the families crate's `render_model` over the
/// corpus' template and the stand-in tokenizer, with `literal_tags` overridden
/// with the corpus' `controls` (the stand-in's own control tokens are not the
/// pack's; the marks must be the generator's).
fn corpus_model(corpus: &Value) -> RenderModel {
    let source = corpus["template"].as_str().expect("the corpus carries the template");
    let tok: &'static Bpe = Box::leak(Box::new(fake_bpe()));
    let mut model = glimmer_basalt::render_model(tok, source).expect("the corpus' template compiles");
    let controls: Vec<&str> = corpus["controls"]
        .as_array()
        .expect("the corpus carries the controls")
        .iter()
        .map(|v| v.as_str().expect("a control is a string"))
        .collect();
    model.literal_tags = dialect::literal_tags(&controls);
    model
}

/// The arm's template of the corpus model: the model's own renderer source,
/// compiled. The `dyn Renderer` hides its compiled template, and the direct
/// `museglimmer::render` call (kept for the fixed date, see the module doc)
/// needs one, so it is built from `model.renderer.source()` - the template
/// `render_model` built - never from the corpus text compiled afresh.
fn corpus_template(model: &RenderModel) -> flowtilla_models::jinja::ChatTemplate {
    flowtilla_models::jinja::ChatTemplate::new(model.renderer.source()).expect("the model's renderer template compiles")
}

/// One case's arm inputs (thinking, effort, today): the derivation
/// `render.rs`'s `render_text` lands on from a request - thinking from the
/// case's `enable_thinking`, the effort through `minimal_off` (minimal is
/// thinking off, no effort) and then the model's `effort_level`, and today the
/// case's `current_date` (the clock case's `clock`).
fn case_inputs(model: &RenderModel, case: &Value) -> (bool, Option<String>, String) {
    let kwargs_after = &case["kwargs_after"];
    let mut thinking = kwargs_after.get("enable_thinking").and_then(Value::as_bool) != Some(false);
    let mut effort = kwargs_after
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .map(str::to_string);
    if model.minimal_off && effort.as_deref() == Some("minimal") {
        thinking = false;
        effort = None;
    }
    let effort = effort.map(|e| (model.effort_level)(&e).expect("the Glimmer effort hook never refuses"));
    let today = case["kwargs"]
        .get("current_date")
        .and_then(Value::as_str)
        .or_else(|| case.get("clock").and_then(Value::as_str))
        .unwrap_or_else(|| panic!("case {} names no date", case["name"]))
        .to_string();
    (thinking, effort, today)
}

/// One case's tools: `None` for the corpus' JSON `null`.
fn case_tools(case: &Value) -> Option<Value> {
    case.get("tools").filter(|v| !v.is_null()).cloned()
}

/// One of the corpus' offsets as a `usize` (the corpus' numbers are small;
/// the conversion saturates rather than truncating on a 32-bit target).
fn offset(value: &Value) -> usize {
    value.as_u64().and_then(|n| usize::try_from(n).ok()).unwrap_or_default()
}

/// The golden's spans/cuts as `(usize, usize)` / `usize` lists.
fn spans(value: &Value) -> Vec<(usize, usize)> {
    value
        .as_array()
        .map(|list| list.iter().map(|pair| (offset(&pair[0]), offset(&pair[1]))).collect())
        .unwrap_or_default()
}

fn numbers(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .map(|list| list.iter().map(offset).collect())
        .unwrap_or_default()
}

/// Where two texts first differ, as a short report.
fn first_difference(golden: &str, got: &str) -> String {
    match golden.bytes().zip(got.bytes()).position(|(a, b)| a != b) {
        Some(at) => format!("first differing byte at {at}"),
        None if golden.len() == got.len() => "identical".to_string(),
        None => format!("one is a prefix of the other ({} vs {} bytes)", golden.len(), got.len()),
    }
}

/// The arm's answer to a case the reference raised: the 400 with its message.
fn check_refusal(name: &str, error: &Value, result: &Result<Rendered, EngineError>, mismatches: &mut Vec<String>) {
    match result {
        Ok(_) => mismatches.push(format!(
            "{name}: the reference raised {:?}, the render answered Ok",
            error["message"]
        )),
        Err(EngineError::Failed {
            status: Some(400),
            kind,
            message,
        }) => {
            if kind != "invalid_request_error" {
                mismatches.push(format!("{name}: the refusal's kind is {kind:?}, not the 400's"));
            }
            let golden = error["message"].as_str().unwrap_or_default();
            if message != golden {
                mismatches.push(format!(
                    "{name}: the refusal's message differs: {} vs {golden:?}",
                    first_difference(golden, message)
                ));
            }
        }
        Err(other) => mismatches.push(format!(
            "{name}: the reference raised {:?}, the render answered {other:?}",
            error["message"]
        )),
    }
}

/// The arm's answer to a corpus case: the `text` byte for byte, the `plain`
/// spans against `plain_bytes`, the cuts.
fn check_golden(name: &str, case: &Value, result: &Result<Rendered, EngineError>, mismatches: &mut Vec<String>) {
    match result {
        Ok((body, plain, cuts)) => {
            let golden_text = case["text"].as_str().unwrap_or_default();
            if body != golden_text {
                mismatches.push(format!(
                    "{name}: the body differs from the corpus ({}), {} vs {} bytes",
                    first_difference(golden_text, body),
                    body.len(),
                    golden_text.len()
                ));
            }
            let golden_plain = spans(&case["plain_bytes"]);
            if *plain != golden_plain {
                mismatches.push(format!("{name}: the plain spans differ: {plain:?} vs {golden_plain:?}"));
            }
            let golden_cuts = numbers(&case["cuts"]);
            if *cuts != golden_cuts {
                mismatches.push(format!("{name}: the cuts differ: {cuts:?} vs {golden_cuts:?}"));
            }
        }
        Err(err) => mismatches.push(format!("{name}: the render refused: {err}")),
    }
}

/// `P4a` item 4: every corpus case replays to the reference's own output -
/// the `text` byte for byte, the `plain` spans against `plain_bytes`, the
/// cuts - or the reference's error as the arm's 400 with its message. Every
/// mismatch is collected and the test fails once listing them; the case count
/// is asserted positive and equal to the corpus' (every case accounted for:
/// compared or `RUST_DIFFERS`).
#[test]
fn render_matches_the_museglimmer_render_corpus() {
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
        glimmer_basalt::media().video_pad,
        "the model's renderer carries the Muse Glimmer family's media values"
    );
    // Direct call with the case's fixed date, over the model's own template
    // source: `model.renderer.render` hard-codes `utc_today()`, so it cannot
    // replay the corpus' fixed `current_date` values deterministically.
    let template = corpus_template(&model);
    let mut checked = 0usize;
    let mut differs = 0usize;
    let mut mismatches: Vec<String> = Vec::new();
    for case in cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        let (thinking, effort, today) = case_inputs(&model, case);
        let tools = case_tools(case);
        let result = museglimmer::render(
            &model,
            &template,
            &case["messages"],
            tools.as_ref(),
            thinking,
            effort.as_deref(),
            &today,
        );
        if let Some(error) = case.get("error") {
            // The reference raised: the arm answers the 400 with its message.
            check_refusal(name, error, &result, &mut mismatches);
            checked += 1;
            continue;
        }
        if let Some((_, reason)) = RUST_DIFFERS.iter().find(|(listed, _)| *listed == name) {
            // Pinned: the case is in the corpus and the port's output differs
            // from the golden for the reason the entry names.
            match &result {
                Ok((body, _, _)) => {
                    let golden = case["text"].as_str().unwrap_or_default();
                    assert_ne!(
                        body, golden,
                        "{name}: the port matches the golden - {reason} - drop the RUST_DIFFERS entry"
                    );
                }
                Err(err) => panic!("{name}: the pinned case refuses ({err}), a body was expected"),
            }
            differs += 1;
            continue;
        }
        check_golden(name, case, &result, &mut mismatches);
        checked += 1;
    }
    assert!(!cases.is_empty(), "the corpus carries no cases");
    assert_eq!(checked + differs, cases.len(), "every corpus case is accounted for");
    assert!(checked > 0, "the replay compared no case at all");
    assert!(
        mismatches.is_empty(),
        "{} corpus case(s) differ from the golden:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
}

/// Every `RUST_DIFFERS` entry names a corpus case (the main test pins the
/// difference itself; this pins the entry's place in the corpus).
#[test]
fn the_rust_differs_entries_name_corpus_cases() {
    let corpus = corpus();
    let cases = corpus["cases"].as_array().expect("the corpus has cases");
    for (name, _) in RUST_DIFFERS {
        assert!(
            cases.iter().any(|case| case["name"].as_str() == Some(name)),
            "rust_differs case {name} is not in the corpus"
        );
    }
}

// ---------------------------------------------------------------- end to end

/// The model the end-to-end renders use: the corpus' template over the
/// stand-in tokenizer, the corpus' controls as the literal tags.
fn e2e_model() -> RenderModel {
    corpus_model(&corpus())
}

/// A one-user-turn request with the given parts and cap.
fn user_req(parts: Vec<ContentPart>, max_new: u32) -> GenRequest {
    GenRequest::new(Prompt::Messages(vec![ChatMessage::new(Role::User, parts)]), max_new)
}

/// The render's body opens with the dialect's BOS and ends with the
/// generation's opening.
fn assert_glimmer_body(body: &str, what: &str) {
    assert!(
        body.starts_with(dialect::BOS),
        "{what}: the body does not open with the BOS: {:?}",
        &body[..body.len().min(40)]
    );
    assert!(
        body.ends_with("<|start|>assistant"),
        "{what}: the body does not end with the generation's opening: {:?}",
        &body[body.len().saturating_sub(40)..]
    );
}

/// End to end through `render::render`: a user-only request.
#[test]
fn e2e_user_only_opens_with_bos_and_ends_with_the_generation_opening() {
    let model = e2e_model();
    let req = user_req(vec![ContentPart::Text("Hello!".to_string())], 64);
    let (prompt, _) = render(&model, &req, MAX_CONTEXT).expect("the user-only render");
    assert_glimmer_body(&prompt.body, "the user-only render");
}

/// End to end through `render::render`: a request carrying one tool.
#[test]
fn e2e_one_tool_opens_with_bos_and_ends_with_the_generation_opening() {
    let model = e2e_model();
    let mut req = user_req(vec![ContentPart::Text("Weather in Paris?".to_string())], 64);
    req.tools = vec![ToolSpec::new(
        "get_weather".to_string(),
        r#"{"type": "object", "properties": {"city": {"type": "string"}}}"#.to_string(),
    )];
    let (prompt, _) = render(&model, &req, MAX_CONTEXT).expect("the one-tool render");
    assert_glimmer_body(&prompt.body, "the one-tool render");
}

/// End to end through `render::render`: a user message with an image part -
/// the template writes the dialect's `<|patch|>` for it (the template's
/// `image` part type, `chat_template.jinja` 42-43).
#[test]
fn e2e_image_part_holds_the_dialects_patch() {
    let model = e2e_model();
    let req = user_req(
        vec![
            ContentPart::Text("Look at this: ".to_string()),
            ContentPart::Image { url: "x".to_string() },
        ],
        64,
    );
    let (prompt, _) = render(&model, &req, MAX_CONTEXT).expect("the image render");
    assert_glimmer_body(&prompt.body, "the image render");
    assert!(
        prompt.body.contains(dialect::IMAGE_PAD),
        "the image render does not hold the dialect's image pad: {:?}",
        &prompt.body[..prompt.body.len().min(400)]
    );
}

/// The dialect's `effort_level` through the hook (museglimmer.py 255-264):
/// low, medium and high are its own, max is its xhigh, none and minimal are
/// its low, and a run of digits is the level of the nearest reasoning
/// strength (8, 32, 256, 512) - a tie keeps the FIRST of EFFORTS in order.
/// The corpus' effort cases pin the text levels through the replay; this
/// pins the hook's digit typing and the tie.
#[test]
fn the_effort_hook_types_digits_and_maps_the_levels() {
    let hook = museglimmer::effort_hook;
    assert_eq!(hook("low").unwrap(), "low");
    assert_eq!(hook("medium").unwrap(), "medium");
    assert_eq!(hook("high").unwrap(), "high");
    assert_eq!(hook("xhigh").unwrap(), "xhigh");
    assert_eq!(hook("max").unwrap(), "xhigh");
    assert_eq!(hook("none").unwrap(), "low");
    assert_eq!(hook("minimal").unwrap(), "low");
    assert_eq!(hook("foo").unwrap(), "foo");
    // A run of digits: the nearest strength of 8, 32, 256, 512.
    assert_eq!(hook("8").unwrap(), "low");
    assert_eq!(hook("32").unwrap(), "medium");
    assert_eq!(hook("256").unwrap(), "high");
    assert_eq!(hook("512").unwrap(), "xhigh");
    assert_eq!(hook("19").unwrap(), "low", "11 from 8, 13 from 32");
    assert_eq!(hook("385").unwrap(), "xhigh", "129 from 256, 127 from 512");
    assert_eq!(hook("20").unwrap(), "low", "a 12/12 tie keeps the first");
    // The hook never refuses: the Err is the seam's refusal shape.
    assert!(hook("").is_ok());
}

/// `utc_today`: today's UTC date as `YYYY-MM-DD` (the civil-from-days helper;
/// `rust_differs`: Python's `datetime.now()` is the LOCAL date - see
/// `museglimmer::render`'s doc).
#[test]
fn utc_today_is_a_yyyy_mm_dd_date() {
    let today = museglimmer::utc_today();
    let parts: Vec<&str> = today.split('-').collect();
    assert_eq!(parts.len(), 3, "{today} is not a date");
    assert_eq!(parts[0].len(), 4, "{today}: the year is not four digits");
    assert_eq!(parts[1].len(), 2, "{today}: the month is not two digits");
    assert_eq!(parts[2].len(), 2, "{today}: the day is not two digits");
    for part in &parts {
        assert!(part.bytes().all(|b| b.is_ascii_digit()), "{today} is not a date");
    }
    let month: u32 = parts[1].parse().unwrap();
    let day: u32 = parts[2].parse().unwrap();
    assert!((1..=12).contains(&month), "{today}: the month is out of range");
    assert!((1..=31).contains(&day), "{today}: the day is out of range");
}

/// `render_model`'s wiring (museglimmer.py 237-295): the base's `no_think_lead`
/// "" (the dialect does not override it, __init__.py 26), `minimal_off` true
/// (the base `minimal_effort = False`, __init__.py 38), `fit_max_tokens` false,
/// the dialect's `forced_opening` (291-295) and its caps (252-253) in Python's
/// key order.
#[test]
fn the_render_model_carries_the_dialects_words() {
    let model = corpus_model(&corpus());
    assert_eq!(model.no_think_lead, "");
    assert!(model.minimal_off);
    assert!(!model.fit_max_tokens);
    assert_eq!((model.forced_opening)(None), " to=");
    assert_eq!(
        (model.forced_opening)(Some("get_weather")),
        " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
    );
    assert_eq!(
        Value::Object(model.caps.clone()),
        json!({
            "supports_tool_calls": true,
            "supports_parallel_tool_calls": true,
            "supports_reasoning_effort": true,
            "supports_system_role": true,
            "supports_preserve_reasoning": true
        })
    );
}
