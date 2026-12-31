#![allow(clippy::unwrap_used, clippy::expect_used)]
//! `Mistral5Template.render_spans` (`serve/models/mistral5.py`) against the
//! Python-made corpus `tests/data/mistral5/render_corpus.json`.
//!
//! The corpus stores Python's code-point offsets; they are converted to
//! UTF-8 byte offsets of the golden prompt before comparing with the Rust
//! `plain`/`cuts`.

use flowtilla_families::mistral5::render::render_spans;
use serde_json::Value;

// `pub`: the shared file holds both lists; each test binary uses one of
// them, and a private module would leave the other dead.
#[path = "support/mistral5_rust_differs.rs"]
pub mod mistral5_rust_differs;

use mistral5_rust_differs::RENDER_RUST_DIFFERS as RUST_DIFFERS;

/// A golden code-point offset as a byte offset of `prompt`.
fn cp_to_byte(prompt: &str, cp_offset: usize) -> usize {
    prompt
        .char_indices()
        .nth(cp_offset)
        .map_or(prompt.len(), |(byte, _)| byte)
}

fn us(value: &Value) -> usize {
    usize::try_from(value.as_u64().unwrap()).unwrap()
}

#[test]
fn mistral5_render_matches_the_corpus() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/mistral5/render_corpus.json");
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let corpus: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {path}: {e}"));
    let cases = corpus["cases"].as_array().unwrap_or_else(|| panic!("{path}: no cases"));
    assert!(
        cases.len() >= 40,
        "the corpus has at least 40 cases, got {}",
        cases.len()
    );

    let mut fails: Vec<String> = Vec::new();
    for case in cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>").to_string();
        let kwargs = case.get("kwargs").cloned().unwrap_or(Value::Null);
        let kw = |key: &str| kwargs.as_object().and_then(|o| o.get(key)).filter(|v| !v.is_null());
        let enable_thinking = kw("enable_thinking").and_then(Value::as_bool);
        let reasoning_effort = kw("reasoning_effort").and_then(Value::as_str);
        let preserve_thinking = kw("preserve_thinking").and_then(Value::as_bool);
        // `json_schema` is not null-filtered: an explicit `null` in the
        // corpus is Python's `None` and must reach `render_spans` as
        // `Some(&Value::Null)`, which it treats as absent.
        let json_schema = kwargs.as_object().and_then(|o| o.get("json_schema"));
        let tools = case.get("tools").filter(|t| !t.is_null());
        let got = render_spans(
            &case["messages"],
            tools,
            enable_thinking,
            reasoning_effort,
            preserve_thinking,
            json_schema,
        );
        if let Some(want_error) = case.get("error").and_then(Value::as_str) {
            match got {
                Err(err) if err == want_error => {}
                Err(err) => fails.push(format!("{name}: error {err:?}, expected {want_error:?}")),
                Ok(_) => fails.push(format!("{name}: expected error {want_error:?}, rendered")),
            }
            continue;
        }
        let Some(want_prompt) = case.get("prompt").and_then(Value::as_str) else {
            fails.push(format!("{name}: neither prompt nor error in the corpus"));
            continue;
        };
        if let Some((_, reason)) = RUST_DIFFERS.iter().find(|(differs, _)| *differs == name) {
            match got {
                Ok((prompt, _, _)) if prompt != want_prompt => {
                    println!("rust_differs: {name}: {reason}");
                }
                Ok(_) => fails.push(format!("{name}: rust_differs case unexpectedly matches")),
                Err(err) => fails.push(format!("{name}: rust_differs case refused: {err}")),
            }
            continue;
        }
        let Ok((prompt, plain, cuts)) = got else {
            fails.push(format!("{name}: refused: {}", got.unwrap_err()));
            continue;
        };
        if prompt != want_prompt {
            fails.push(format!(
                "{name}: prompt differs:\n got {prompt:?}\nwant {want_prompt:?}"
            ));
        }
        let want_plain: Vec<(usize, usize)> = case["plain"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: no plain"))
            .iter()
            .map(|pair| {
                let pair = pair.as_array().unwrap();
                (
                    cp_to_byte(want_prompt, us(&pair[0])),
                    cp_to_byte(want_prompt, us(&pair[1])),
                )
            })
            .collect();
        if plain != want_plain {
            fails.push(format!("{name}: plain differs: got {plain:?}, expected {want_plain:?}"));
        }
        let want_cuts: Vec<usize> = case["cuts"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: no cuts"))
            .iter()
            .map(|c| cp_to_byte(want_prompt, us(c)))
            .collect();
        if cuts != want_cuts {
            fails.push(format!("{name}: cuts differ: got {cuts:?}, expected {want_cuts:?}"));
        }
    }
    for fail in &fails {
        println!("MISMATCH: {fail}");
    }
    assert!(fails.is_empty(), "{} mismatches", fails.len());
}

/// Thinking off renders exactly as effort `low` (Python's
/// `Mistral5Template.render_spans`, kept on purpose: see
/// `mistral5::engines::basalt::shape_dialect`): Python's own corpus rows
/// for thinking off, with no effort and with `high`, hold the effort
/// `low` prompt, and so does the Rust render of thinking off. (Effort
/// `none` reaches the render as thinking off: the API layer's
/// `reasoning_spec` maps it, and its own tests pin that.)
#[test]
fn thinking_off_renders_as_effort_low() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/mistral5/render_corpus.json");
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let corpus: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {path}: {e}"));
    let cases = corpus["cases"].as_array().unwrap_or_else(|| panic!("{path}: no cases"));
    let prompt_of = |name: &str| -> String {
        let case = cases
            .iter()
            .find(|c| c["name"].as_str() == Some(name))
            .unwrap_or_else(|| panic!("{path}: no case {name}"));
        case["prompt"]
            .as_str()
            .unwrap_or_else(|| panic!("{name}: no prompt"))
            .to_string()
    };
    let low = prompt_of("effort_low");
    assert!(
        low.contains(r#"[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]"#),
        "{low}"
    );
    assert_eq!(prompt_of("enable_thinking_false"), low);
    assert_eq!(prompt_of("enable_thinking_false_with_high"), low);

    let messages: Value = serde_json::json!([{"role": "user", "content": "Hi"}]);
    let (off, _, _) = render_spans(&messages, None, Some(false), None, None, None)
        .unwrap_or_else(|e| panic!("thinking off renders: {e}"));
    assert_eq!(off, low);
}
