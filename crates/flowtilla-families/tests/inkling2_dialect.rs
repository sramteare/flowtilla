use flowtilla_families::inkling2::dialect::{
    effort_level, forced_opening, literal_tags, template_kwargs, END, END_TURN, HEADER, IMAGE, IMAGE_PAD,
    IN_ENGINE_VISION, MARK0, MAX_EFFORT, NAME, NONE_EFFORT, OWN_TOKENS, STOP_TEXTS, TEXT, THINK, TOOL_ERROR, TOOL_JSON,
    TOOL_TEXT,
};
use flowtilla_families::inkling2::{INKLING2_STOP_TEXTS, SPEC};
use flowtilla_models::effort::EffortInput;
use serde_json::{json, Value};
use std::path::PathBuf;

fn corpus_path() -> PathBuf {
    PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/inkling2/dialect_corpus.json"
    ))
}

fn render_corpus_path() -> PathBuf {
    PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/inkling2/render_corpus.json"
    ))
}

fn read_corpus() -> Value {
    let text =
        std::fs::read_to_string(corpus_path()).unwrap_or_else(|error| panic!("read dialect_corpus.json: {error}"));
    serde_json::from_str(&text).unwrap_or_else(|error| panic!("parse dialect_corpus.json: {error}"))
}

fn read_render_corpus() -> Value {
    let text = std::fs::read_to_string(render_corpus_path())
        .unwrap_or_else(|error| panic!("read render_corpus.json: {error}"));
    serde_json::from_str(&text).unwrap_or_else(|error| panic!("parse render_corpus.json: {error}"))
}

fn section(corpus: &Value, name: &str) -> Vec<Value> {
    corpus[name]
        .as_array()
        .map_or_else(|| panic!("the corpus section {name} is not an array"), Vec::clone)
}

fn string_array(values: &[&str]) -> Value {
    Value::Array(values.iter().map(|value| Value::String((*value).to_string())).collect())
}

fn check_recorded(dialect: &Value, key: &str, got: &Value, fails: &mut Vec<String>) {
    let want = &dialect[key];
    if want != got {
        fails.push(format!("{key}: got {got}, want {want}"));
    }
}

fn check_literal_tags(got: &[(String, char)], want: &[Value]) {
    let mut fails = Vec::new();
    if got.len() != want.len() {
        fails.push(format!("entry count: got {}, want {}", got.len(), want.len()));
    }
    for (index, (tag, mark)) in got.iter().enumerate() {
        let Some(entry) = want.get(index) else {
            break;
        };
        let want_tag = entry[0].as_str().unwrap_or_default();
        let want_mark = entry[1].as_u64().unwrap_or(u64::MAX);
        if tag != want_tag || u64::from(u32::from(*mark)) != want_mark {
            fails.push(format!(
                "literal_tags[{index}]: got ({tag:?}, {}), want {entry}",
                u32::from(*mark)
            ));
        }
    }
    assert!(
        fails.is_empty(),
        "{} literal_tags mismatch(es):\n{}",
        fails.len(),
        fails.join("\n")
    );
}

#[test]
fn constants_match_corpus() {
    let corpus = read_corpus();
    let constants = &corpus["constants"];
    assert_eq!(constants.as_object().map_or(0, serde_json::Map::len), 13);
    let mut fails = Vec::new();
    let strings: [(&str, &str, &Value); 10] = [
        ("HEADER", HEADER, &constants["HEADER"]),
        ("THINK", THINK, &constants["THINK"]),
        ("TEXT", TEXT, &constants["TEXT"]),
        ("TOOL_ERROR", TOOL_ERROR, &constants["TOOL_ERROR"]),
        ("TOOL_TEXT", TOOL_TEXT, &constants["TOOL_TEXT"]),
        ("TOOL_JSON", TOOL_JSON, &constants["TOOL_JSON"]),
        ("END", END, &constants["END"]),
        ("END_TURN", END_TURN, &constants["END_TURN"]),
        ("IMAGE", IMAGE, &constants["IMAGE"]),
        ("IMAGE_PAD", IMAGE_PAD, &constants["IMAGE_PAD"]),
    ];
    for (key, got, want) in strings {
        if want.as_str() != Some(got) {
            fails.push(format!("{key}: got {got:?}, want {want}"));
        }
    }
    if string_array(&OWN_TOKENS) != constants["OWN_TOKENS"] {
        fails.push(format!(
            "OWN_TOKENS: got {:?}, want {}",
            OWN_TOKENS, constants["OWN_TOKENS"]
        ));
    }
    if constants["MARK0"].as_u64() != Some(u64::from(MARK0)) {
        fails.push(format!("MARK0: got {MARK0}, want {}", constants["MARK0"]));
    }
    if constants["MAX_EFFORT"].as_f64() != Some(MAX_EFFORT) {
        fails.push(format!(
            "MAX_EFFORT: got {MAX_EFFORT}, want {}",
            constants["MAX_EFFORT"]
        ));
    }
    assert!(
        fails.is_empty(),
        "{} constant mismatch(es):\n{}",
        fails.len(),
        fails.join("\n")
    );
}

#[test]
fn class_attributes_match_spec() {
    let corpus = read_corpus();
    let dialect = &corpus["dialect"];
    assert_eq!(dialect.as_object().map_or(0, serde_json::Map::len), 23);
    let mut fails = Vec::new();
    let checks = [
        ("name", Value::String(SPEC.name.to_string())),
        ("stop_texts", string_array(SPEC.stop_texts)),
        ("reasoning_close", Value::String(SPEC.reasoning_close.to_string())),
        ("reasoning_wrap_up", Value::String(SPEC.reasoning_wrap_up.to_string())),
        ("answer_lead", Value::String(SPEC.answer_lead.to_string())),
        ("reasoning_ban", Value::String(SPEC.reasoning_ban.to_string())),
        ("forced_call_ends_reply", Value::Bool(SPEC.forced_call_ends_reply)),
        ("nothink_lead", Value::String(SPEC.nothink_lead.to_string())),
        ("call_newlines", json!(SPEC.call_newlines)),
        ("thinks_in_blocks", Value::Bool(SPEC.thinks_in_blocks)),
        ("minimal_effort", Value::Bool(SPEC.minimal_effort)),
        ("image_pad", Value::String(SPEC.image_pad.to_string())),
        ("image_start", Value::String(SPEC.image_start.to_string())),
        ("video_pad", Value::String(SPEC.video_pad.to_string())),
        ("video_marker", Value::String(SPEC.video_marker.to_string())),
        ("video_max_tokens", json!(SPEC.video_max_tokens)),
        ("vision_layers_key", Value::String(SPEC.vision_layers_key.to_string())),
        ("marked_controls", string_array(SPEC.marked_controls)),
        (
            "caps",
            json!({
                "supports_tool_calls": SPEC.caps.supports_tool_calls,
                "supports_parallel_tool_calls": SPEC.caps.supports_parallel_tool_calls,
                "supports_reasoning_effort": SPEC.caps.supports_reasoning_effort,
                "supports_system_role": SPEC.caps.supports_system_role,
                "supports_preserve_reasoning": SPEC.caps.supports_preserve_reasoning
            }),
        ),
    ];
    for (key, got) in checks {
        check_recorded(dialect, key, &got, &mut fails);
    }
    check_recorded(dialect, "none_effort", &Value::Bool(NONE_EFFORT), &mut fails);
    check_recorded(dialect, "in_engine_vision", &Value::Bool(IN_ENGINE_VISION), &mut fails);
    check_recorded(dialect, "effort_turn", &Value::String(String::new()), &mut fails);
    check_recorded(dialect, "grammar_bans_thinking", &Value::Bool(false), &mut fails);
    assert_eq!(INKLING2_STOP_TEXTS, STOP_TEXTS);
    assert_eq!(SPEC.name, NAME);
    assert!(
        fails.is_empty(),
        "{} dialect mismatch(es):\n{}",
        fails.len(),
        fails.join("\n")
    );
}

#[test]
fn effort_level_matches_corpus() {
    let cases = section(&read_corpus(), "effort_level");
    assert_eq!(cases.len(), 15);
    let mut fails = Vec::new();
    for (index, case) in cases.iter().enumerate() {
        let input = &case["input"];
        let level = if let Some(text) = input.as_str() {
            EffortInput::Str(text.to_string())
        } else if let Some(number) = input.as_i64() {
            EffortInput::Int(number)
        } else if input.is_null() {
            EffortInput::Null
        } else {
            fails.push(format!("case {index}: unsupported input {input}"));
            continue;
        };
        let got = effort_level(&level);
        let matches = if let Some(want) = case["result"].as_f64() {
            got.as_f64() == Some(want)
        } else {
            got == case["result"]
        };
        if !matches {
            fails.push(format!("effort_level({input}): got {got}, want {}", case["result"]));
        }
    }
    assert!(
        fails.is_empty(),
        "{} effort_level mismatch(es):\n{}",
        fails.len(),
        fails.join("\n")
    );
}

#[test]
fn template_kwargs_matches_corpus() {
    let cases = section(&read_corpus(), "template_kwargs");
    assert_eq!(cases.len(), 6);
    let mut fails = Vec::new();
    for (index, case) in cases.iter().enumerate() {
        let Some(input) = case["input"].as_object() else {
            fails.push(format!("case {index}: input is not an object"));
            continue;
        };
        let got = Value::Object(template_kwargs(input));
        let got_text =
            serde_json::to_string(&got).unwrap_or_else(|error| panic!("serialize template_kwargs result: {error}"));
        let want_text = serde_json::to_string(&case["result"])
            .unwrap_or_else(|error| panic!("serialize template_kwargs expectation: {error}"));
        if got_text != want_text {
            fails.push(format!("template_kwargs({input:?}): got {got_text}, want {want_text}"));
        }
    }
    assert!(
        fails.is_empty(),
        "{} template_kwargs mismatch(es):\n{}",
        fails.len(),
        fails.join("\n")
    );
}

#[test]
fn forced_opening_matches_corpus() {
    let cases = section(&read_corpus(), "forced_opening");
    assert_eq!(cases.len(), 6);
    let mut fails = Vec::new();
    for (index, case) in cases.iter().enumerate() {
        let input = &case["input"];
        let name = if input.is_null() {
            None
        } else if let Some(name) = input.as_str() {
            Some(name)
        } else {
            fails.push(format!("case {index}: input is neither null nor a string: {input}"));
            continue;
        };
        let got = forced_opening(name);
        let Some(want) = case["result"].as_str() else {
            fails.push(format!("case {index}: result is not a string: {case}"));
            continue;
        };
        if got != want {
            fails.push(format!("forced_opening({input}): got {got:?}, want {want:?}"));
        }
    }
    assert!(
        fails.is_empty(),
        "{} forced_opening mismatch(es):\n{}",
        fails.len(),
        fails.join("\n")
    );
}

#[test]
fn literal_tags_matches_corpus() {
    let corpus = read_corpus();
    let render = read_render_corpus();
    let control_values = section(&render, "controls");
    assert_eq!(control_values.len(), 16);
    let controls: Vec<&str> = control_values
        .iter()
        .map(|value| {
            value
                .as_str()
                .unwrap_or_else(|| panic!("control is not a string: {value}"))
        })
        .collect();
    let want = section(&corpus, "literal_tags");
    assert_eq!(want.len(), 26);
    check_literal_tags(&literal_tags(&controls), &want);
}

#[test]
fn literal_tags_empty_matches_corpus() {
    let corpus = read_corpus();
    let want = section(&corpus, "literal_tags_empty");
    assert_eq!(want.len(), 26);
    check_literal_tags(&literal_tags(&[]), &want);
}
