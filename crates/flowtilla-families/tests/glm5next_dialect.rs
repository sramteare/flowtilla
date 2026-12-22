use flowtilla_families::glm5next::dialect::{
    effort_level, forced_opening, literal_tags, template_kwargs, video_text, GlmParser, CALL, CALL_END, CALL_NEWLINES,
    HOLD, IMAGE_PAD, IMAGE_START, KEY, KEY_END, NAME, REASONING_CLOSE, RESPONSE, RESPONSE_END, STOP_TEXTS, THINK,
    THINK_END, VALUE, VALUE_END, VIDEO_MARKER, VIDEO_PAD,
};
use flowtilla_families::glm5next::{GLM5NEXT_STOP_TEXTS, SPEC};
use flowtilla_models::effort::EffortInput;
use flowtilla_models::parse::{Event, EventKind, ToolCall};
use serde_json::{json, Value};
use std::path::PathBuf;

fn corpus_path() -> PathBuf {
    PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/glm5next/parser_corpus.json"
    ))
}

fn read_corpus() -> Value {
    let text =
        std::fs::read_to_string(corpus_path()).unwrap_or_else(|error| panic!("read parser_corpus.json: {error}"));
    serde_json::from_str(&text).unwrap_or_else(|error| panic!("parse parser_corpus.json: {error}"))
}

fn section(corpus: &Value, name: &str) -> Vec<Value> {
    corpus[name]
        .as_array()
        .map_or_else(|| panic!("the corpus section {name} is not an array"), Vec::clone)
}

fn kind_of(text: &str) -> Option<EventKind> {
    match text {
        "reasoning" => Some(EventKind::Reasoning),
        "content" => Some(EventKind::Content),
        "tool_call" => Some(EventKind::ToolCall),
        "tool_start" => Some(EventKind::ToolStart),
        "tool_args" => Some(EventKind::ToolArgs),
        _ => None,
    }
}

fn want_event(value: &Value) -> Event {
    let kind = kind_of(value["kind"].as_str().unwrap_or_default())
        .unwrap_or_else(|| panic!("event kind is not one of the five: {value}"));
    let text = value["text"]
        .as_str()
        .unwrap_or_else(|| panic!("event text is not a string: {value}"))
        .to_string();
    let call = if value["call"].is_null() {
        None
    } else {
        Some(ToolCall {
            name: value["call"]["name"]
                .as_str()
                .unwrap_or_else(|| panic!("call name is not a string: {value}"))
                .to_string(),
            arguments: value["call"]["arguments"].clone(),
            id: String::new(),
        })
    };
    Event { kind, text, call }
}

fn events(value: &Value) -> Vec<Event> {
    value
        .as_array()
        .map_or_else(Vec::new, Vec::clone)
        .iter()
        .map(want_event)
        .collect()
}

fn string_array(values: &[&str]) -> Value {
    Value::Array(values.iter().map(|value| Value::String((*value).to_string())).collect())
}

fn check_recorded(dialect: &Value, key: &str, got: &Value, base: &Value, fails: &mut Vec<String>) {
    let want = if dialect[key].is_null() {
        base.clone()
    } else {
        dialect[key].clone()
    };
    if &want != got {
        fails.push(format!("{key}: got {got}, want {want}"));
    }
}

#[test]
fn constants_match_corpus() {
    let corpus = read_corpus();
    let constants = &corpus["constants"];
    let mut fails = Vec::new();
    let strings: [(&str, &str, &Value); 10] = [
        ("CALL", CALL, &constants["CALL"]),
        ("CALL_END", CALL_END, &constants["CALL_END"]),
        ("KEY", KEY, &constants["KEY"]),
        ("KEY_END", KEY_END, &constants["KEY_END"]),
        ("VALUE", VALUE, &constants["VALUE"]),
        ("VALUE_END", VALUE_END, &constants["VALUE_END"]),
        ("THINK", THINK, &constants["THINK"]),
        ("THINK_END", THINK_END, &constants["THINK_END"]),
        ("RESPONSE", RESPONSE, &constants["RESPONSE"]),
        ("RESPONSE_END", RESPONSE_END, &constants["RESPONSE_END"]),
    ];
    for (key, got, want) in strings {
        if want.as_str() != Some(got) {
            fails.push(format!("{key}: got {got:?}, want {want}"));
        }
    }
    let want_hold = constants["HOLD"].as_array().map_or_else(Vec::new, |values| {
        values
            .iter()
            .map(|value| value.as_str().unwrap_or_default())
            .collect::<Vec<&str>>()
    });
    if want_hold != HOLD.to_vec() {
        fails.push(format!("HOLD: got {HOLD:?}, want {want_hold:?}"));
    }
    assert!(
        fails.is_empty(),
        "{} constant mismatch(es):\n{}",
        fails.len(),
        fails.join("\n")
    );
}

fn check_spec_basics(dialect: &Value, fails: &mut Vec<String>) {
    let checks = [
        (
            "name",
            Value::String(SPEC.name.to_string()),
            Value::String(String::new()),
        ),
        ("stop_texts", string_array(SPEC.stop_texts), Value::Array(Vec::new())),
        (
            "reasoning_close",
            Value::String(SPEC.reasoning_close.to_string()),
            Value::String(String::new()),
        ),
        (
            "reasoning_wrap_up",
            Value::String(SPEC.reasoning_wrap_up.to_string()),
            Value::String(String::new()),
        ),
        (
            "answer_lead",
            Value::String(SPEC.answer_lead.to_string()),
            Value::String(String::new()),
        ),
        (
            "reasoning_ban",
            Value::String(SPEC.reasoning_ban.to_string()),
            Value::String(String::new()),
        ),
        (
            "forced_call_ends_reply",
            Value::Bool(SPEC.forced_call_ends_reply),
            Value::Bool(false),
        ),
        (
            "nothink_lead",
            Value::String(SPEC.nothink_lead.to_string()),
            Value::String(String::new()),
        ),
        ("call_newlines", json!(SPEC.call_newlines), json!(2)),
        (
            "thinks_in_blocks",
            Value::Bool(SPEC.thinks_in_blocks),
            Value::Bool(false),
        ),
        ("minimal_effort", Value::Bool(SPEC.minimal_effort), Value::Bool(false)),
    ];
    for (key, got, base) in checks {
        check_recorded(dialect, key, &got, &base, fails);
    }
}

fn check_spec_media(dialect: &Value, fails: &mut Vec<String>) {
    let checks = [
        (
            "image_pad",
            Value::String(SPEC.image_pad.to_string()),
            Value::String("<|image_pad|>".to_string()),
        ),
        (
            "image_start",
            Value::String(SPEC.image_start.to_string()),
            Value::String("<|vision_start|>".to_string()),
        ),
        (
            "video_pad",
            Value::String(SPEC.video_pad.to_string()),
            Value::String(String::new()),
        ),
        (
            "video_marker",
            Value::String(SPEC.video_marker.to_string()),
            Value::String(String::new()),
        ),
        ("video_max_tokens", json!(SPEC.video_max_tokens), json!(0)),
        (
            "vision_layers_key",
            Value::String(SPEC.vision_layers_key.to_string()),
            Value::String(String::new()),
        ),
        (
            "marked_controls",
            string_array(SPEC.marked_controls),
            Value::Array(Vec::new()),
        ),
    ];
    for (key, got, base) in checks {
        check_recorded(dialect, key, &got, &base, fails);
    }
}

fn check_spec_caps(dialect: &Value, fails: &mut Vec<String>) {
    let caps = SPEC.caps;
    let got = json!({
        "supports_tool_calls": caps.supports_tool_calls,
        "supports_parallel_tool_calls": caps.supports_parallel_tool_calls,
        "supports_reasoning_effort": caps.supports_reasoning_effort,
        "supports_system_role": caps.supports_system_role,
        "supports_preserve_reasoning": caps.supports_preserve_reasoning,
    });
    let base = json!({
        "supports_tool_calls": false,
        "supports_parallel_tool_calls": false,
        "supports_reasoning_effort": false,
        "supports_system_role": false,
        "supports_preserve_reasoning": false,
    });
    check_recorded(dialect, "caps", &got, &base, fails);
}

#[test]
fn class_attributes_match_spec() {
    let corpus = read_corpus();
    let dialect = &corpus["dialect"];
    let mut fails = Vec::new();
    check_spec_basics(dialect, &mut fails);
    check_spec_media(dialect, &mut fails);
    check_spec_caps(dialect, &mut fails);
    assert_eq!(GLM5NEXT_STOP_TEXTS, STOP_TEXTS);
    assert_eq!(SPEC.name, NAME);
    assert_eq!(SPEC.reasoning_close, REASONING_CLOSE);
    assert_eq!(SPEC.call_newlines, CALL_NEWLINES);
    assert_eq!(SPEC.image_pad, IMAGE_PAD);
    assert_eq!(SPEC.image_start, IMAGE_START);
    assert_eq!(SPEC.video_pad, VIDEO_PAD);
    assert_eq!(SPEC.video_marker, VIDEO_MARKER);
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
    assert_eq!(cases.len(), 12);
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
        if let Some(want) = case["output"].as_str() {
            if got.as_ref().ok() != Some(&want.to_string()) {
                fails.push(format!("effort_level({input}): got {got:?}, want {want:?}"));
            }
        } else if let Some(message) = case["error"]["message"].as_str() {
            if got.as_ref().err() != Some(&message.to_string()) {
                fails.push(format!("effort_level({input}): got {got:?}, want error {message:?}"));
            }
        } else {
            fails.push(format!("case {index}: no recorded output or error: {case}"));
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
        if got != case["output"] {
            fails.push(format!(
                "template_kwargs({input:?}): got {got}, want {}",
                case["output"]
            ));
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
    assert_eq!(cases.len(), 5);
    let mut fails = Vec::new();
    for case in &cases {
        let got = forced_opening(case["input"].as_str());
        let want = case["output"].as_str().unwrap_or_default();
        if got != want {
            fails.push(format!(
                "forced_opening({:?}): got {got:?}, want {want:?}",
                case["input"]
            ));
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
fn video_text_matches_corpus() {
    let cases = section(&read_corpus(), "video_text");
    assert_eq!(cases.len(), 2);
    let mut fails = Vec::new();
    for (index, case) in cases.iter().enumerate() {
        let Some(times) = case["times"].as_array() else {
            fails.push(format!("case {index}: times is not an array"));
            continue;
        };
        let times: Vec<f64> = times.iter().map(|value| value.as_f64().unwrap_or(f64::NAN)).collect();
        let rows = usize::try_from(case["rows"].as_u64().unwrap_or(u64::MAX)).unwrap_or(usize::MAX);
        let got = video_text(&times, rows);
        let want = case["output"].as_str().unwrap_or_default();
        if got != want {
            fails.push(format!(
                "video_text(times={times:?}, rows={rows}): got {got:?}, want {want:?}"
            ));
        }
    }
    assert!(
        fails.is_empty(),
        "{} video_text mismatch(es):\n{}",
        fails.len(),
        fails.join("\n")
    );
}

#[test]
fn literal_tags_matches_corpus() {
    let corpus = read_corpus();
    let control_values = section(&corpus, "controls");
    let controls: Vec<&str> = control_values
        .iter()
        .map(|value| value.as_str().unwrap_or_default())
        .collect();
    let got = literal_tags(&controls);
    let want = section(&corpus, "literal_tags");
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
fn parser_matches_corpus() {
    let cases = section(&read_corpus(), "parser");
    assert_eq!(cases.len(), 64);
    let mut fails = Vec::new();
    for case in &cases {
        let name = case["name"].as_str().unwrap_or_default();
        let thinking = case["thinking"].as_bool().unwrap_or(false);
        let stream_tools = case["stream_tools"].as_bool().unwrap_or(true);
        let tools_value = case["tools"].clone();
        let tools = if tools_value.is_null() {
            None
        } else {
            Some(&tools_value)
        };
        let mut parser = GlmParser::new(thinking, tools, stream_tools);
        let mut got = Vec::new();
        for delta in case["deltas"].as_array().map_or_else(Vec::new, Vec::clone) {
            let Some(delta) = delta.as_str() else {
                fails.push(format!("{name}: a delta is not a string"));
                continue;
            };
            got.extend(parser.feed(delta));
        }
        let want = events(&case["events"]);
        if got != want {
            fails.push(format!("{name}: feed events differ:\n got  {got:#?}\n want {want:#?}"));
        }
        let got_finish = parser.finish();
        let want_finish = events(&case["finish"]);
        if got_finish != want_finish {
            fails.push(format!(
                "{name}: finish events differ:\n got  {got_finish:#?}\n want {want_finish:#?}"
            ));
        }
    }
    assert!(
        fails.is_empty(),
        "{} parser mismatch(es):\n{}",
        fails.len(),
        fails.join("\n")
    );
}
