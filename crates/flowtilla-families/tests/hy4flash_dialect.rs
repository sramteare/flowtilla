//! Parity tests for the Hy4-flash dialect and incremental parser.
//!
//! Python `Hy4Parser` branch coverage (case names are in `parser_corpus.json`; numbered,
//! `_chars`, and `_cut_N` variants cover the same branches with different fragmentation):
//! - `feed` plain reasoning/content and plain value fast paths, including stream-tools-off:
//!   `test_no_thinking_starts_in_the_answer`, `test_reasoning_then_answer`,
//!   `test_values_follow_the_declared_schema`, `test_stream_tools_false_drops_cut_call`,
//!   `complete_call_stream_tools_false`, and the `_chars`/`_cut_N` variants.
//! - `_reasoning`: empty buffer, no `<`, think-end before calls, calls before think-end,
//!   held-marker flush and no-flush: `test_reasoning_then_answer`,
//!   `test_the_thinking_may_run_straight_into_the_calls`, `test_a_held_start_that_never_completes_is_text`,
//!   `test_no_split_of_the_stream_changes_what_it_means_1` through `_13` and `_302`, and `_cut_N`.
//! - `_content`: empty buffer, no `<`, calls opener with and without preceding text, and
//!   held-marker flush/no-flush: `test_no_thinking_starts_in_the_answer`,
//!   `test_a_call_after_the_answer`, `test_text_that_looks_like_a_tag_stays_text`,
//!   `test_the_answer_after_the_calls`, and the split/cut variants.
//! - `_call` value: no-`<` empty/nonempty, value-end with and without text, text versus
//!   non-text values, streaming on/off, and hold-back cut/no-cut:
//!   `test_values_follow_the_declared_schema`, `test_without_a_schema_a_value_is_json_when_it_parses`,
//!   `test_unicode_and_markup_in_values`, `test_a_cut_call_is_closed_without_a_tool_call`,
//!   `test_stream_tools_false_drops_cut_call`, and split/cut variants.
//! - `_call` between: calls-end, next call opener, invalid opener with `block_called` false/true,
//!   and an incomplete marker: `test_a_call_with_no_arguments`, `test_parallel_calls_keep_their_order_and_ids`,
//!   `test_malformed_call_block_recovers_without_stalling_or_dropping_tail_13` through `_16`,
//!   and the split variants.
//! - `_call` name: no marks, calls-end recovery, a new call before the old one ends, a key
//!   header, and a call-end header: `test_a_call_after_the_answer`,
//!   `test_parallel_calls_keep_their_order_and_ids`, `test_a_call_with_no_arguments`,
//!   `test_malformed_call_block_recovers_without_stalling_or_dropping_tail_7` through `_12`.
//! - `_call` args: call-end, key opener, incomplete marker, malformed recovery to between,
//!   and malformed recovery to content: `test_a_call_with_no_arguments`,
//!   `test_malformed_call_block_recovers_without_stalling_or_dropping_tail_1` through `_6`,
//!   `test_malformed_call_block_recovers_without_stalling_or_dropping_tail_13` through `_16`.
//! - `_call` key: no marks, key-end, call-end, and calls-end: `test_values_follow_the_declared_schema`,
//!   `test_malformed_call_block_recovers_without_stalling_or_dropping_tail_4` through `_12`.
//! - `_call` open: incomplete value opener, key without a value, and a value opener with
//!   first/subsequent arguments and text/non-text schemas:
//!   `test_values_follow_the_declared_schema`, `test_parallel_calls_keep_their_order_and_ids`,
//!   `test_malformed_call_block_recovers_without_stalling_or_dropping_tail_1` through `_3`.
//! - `finish`: cut value with text/non-text schema and streaming on/off, cut non-value call,
//!   uncalled block with and without a partial call name, called block, and reasoning/content tail:
//!   `test_a_cut_call_is_closed_without_a_tool_call`, `test_stream_tools_false_drops_cut_call`,
//!   `test_a_held_start_that_never_completes_is_text`, `test_a_forced_opening_reads_as_the_model_s_own`,
//!   `test_malformed_call_block_recovers_without_stalling_or_dropping_tail_13` through `_16`,
//!   `test_reasoning_then_answer`, and `test_no_thinking_starts_in_the_answer`.
//!
//! The top-level `dialect_for` records belong to registry selection, not this dialect module;
//! the family's wiring is tested in `tests/hy4flash_render.rs` and `tests/hy4flash_kit.rs`.
//! The recorded dialect attributes not compared below are `answer_lead`, `effort_turn`,
//! `forced_call_ends_reply`, `grammar_bans_thinking`, `marked_controls`, `minimal_effort`,
//! `none_effort`, `nothink_lead`, `reasoning_ban`, `reasoning_wrap_up`, `thinks_in_blocks`,
//! `video_marker`, `video_max_tokens`, `video_pad`, and `vision_layers_key`: they are
//! base-class defaults or engine-spec attributes.

use flowtilla_families::hy4flash::dialect::{
    effort_level, forced_opening, literal_tags, suffix_of, template_kwargs, Hy4Parser, Tags, CALL_NEWLINES, CAPS,
    IN_ENGINE_VISION, NAME, OFFICIAL_SUFFIX,
};
use flowtilla_models::effort::EffortInput;
use flowtilla_models::parse::{Event, EventKind, ToolCall};
use serde_json::{json, Map, Value};
use std::path::PathBuf;

fn parser_corpus_path() -> PathBuf {
    PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/hy4flash/parser_corpus.json"
    ))
}

fn render_corpus_path() -> PathBuf {
    PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/hy4flash/render_corpus.json"
    ))
}

fn read_json(path: PathBuf, name: &str) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|error| panic!("read {name}: {error}"));
    serde_json::from_str(&text).unwrap_or_else(|error| panic!("parse {name}: {error}"))
}

fn read_corpus() -> Value {
    read_json(parser_corpus_path(), "parser_corpus.json")
}

fn read_render_corpus() -> Value {
    read_json(render_corpus_path(), "render_corpus.json")
}

fn section<'a>(corpus: &'a Value, name: &str) -> &'a Value {
    &corpus[name]
}

fn cases<'a>(corpus: &'a Value, label: &str, name: &str) -> &'a [Value] {
    corpus[label][name]
        .as_array()
        .unwrap_or_else(|| panic!("the corpus section {label}.{name} is not an array"))
        .as_slice()
}

fn tags_for(section: &Value) -> Tags {
    let suffix = section["suffix"]
        .as_str()
        .unwrap_or_else(|| panic!("the corpus suffix is not a string"));
    Tags::new(suffix)
}

fn finish_count(checked: usize, wanted: usize, name: &str) {
    assert!(wanted > 0, "the corpus section {name} is empty");
    assert_eq!(checked, wanted, "not every {name} case was checked");
}

fn tags_value(tags: &Tags) -> Map<String, Value> {
    let entries = [
        ("suffix", tags.suffix.as_str()),
        ("start", tags.start.as_str()),
        ("middle", tags.middle.as_str()),
        ("end", tags.end.as_str()),
        ("image_start", tags.image_start.as_str()),
        ("image_pad", tags.image_pad.as_str()),
        ("image_end", tags.image_end.as_str()),
        ("video_start", tags.video_start.as_str()),
        ("video_pad", tags.video_pad.as_str()),
        ("video_end", tags.video_end.as_str()),
        ("reasoning_mode", tags.reasoning_mode.as_str()),
        ("think", tags.think.as_str()),
        ("think_end", tags.think_end.as_str()),
        ("calls", tags.calls.as_str()),
        ("calls_end", tags.calls_end.as_str()),
        ("call", tags.call.as_str()),
        ("call_end", tags.call_end.as_str()),
        ("key", tags.key.as_str()),
        ("key_end", tags.key_end.as_str()),
        ("value", tags.value.as_str()),
        ("value_end", tags.value_end.as_str()),
        ("response", tags.response.as_str()),
        ("response_end", tags.response_end.as_str()),
    ];
    entries
        .into_iter()
        .map(|(key, value)| (key.to_string(), Value::String(value.to_string())))
        .collect()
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

type EventShape = (EventKind, String, Option<(String, Value)>);

fn event_shapes(events: &[Event]) -> Vec<EventShape> {
    events
        .iter()
        .map(|event| {
            (
                event.kind,
                event.text.clone(),
                event
                    .call
                    .as_ref()
                    .map(|call| (call.name.clone(), call.arguments.clone())),
            )
        })
        .collect()
}

fn check_literal_tags(got: &[(String, char)], want: &Value, label: &str, fails: &mut Vec<String>) {
    let want = want
        .as_array()
        .unwrap_or_else(|| panic!("{label}: literal tags are not an array"));
    if got.len() != want.len() {
        fails.push(format!("{label}: entry count: got {}, want {}", got.len(), want.len()));
    }
    for (index, (tag, mark)) in got.iter().enumerate() {
        let Some(entry) = want.get(index) else {
            break;
        };
        let want_tag = entry[0].as_str().unwrap_or_default();
        let want_mark = entry[1].as_u64().unwrap_or(u64::MAX);
        if tag != want_tag || u64::from(u32::from(*mark)) != want_mark {
            fails.push(format!(
                "{label}[{index}]: got ({tag:?}, {}), want {entry}",
                u32::from(*mark)
            ));
        }
    }
}

#[test]
fn suffix_matches_corpus() {
    let corpus = read_corpus();
    let mut checked = 0;
    let mut wanted = 0;
    let mut fails = Vec::new();
    for label in ["official", "pack"] {
        let recorded = &corpus[label]["suffix"];
        let Some(want) = recorded.as_str() else {
            fails.push(format!("{label}: suffix is not a string"));
            continue;
        };
        let tags = tags_for(&corpus[label]);
        if tags.suffix != want {
            fails.push(format!("{label}: got {:?}, want {want:?}", tags.suffix));
        }
        if label == "official" && OFFICIAL_SUFFIX != want {
            fails.push(format!(
                "official OFFICIAL_SUFFIX: got {OFFICIAL_SUFFIX:?}, want {want:?}"
            ));
        }
        checked += 1;
        wanted += 1;
    }
    finish_count(checked, wanted, "suffix");
    assert!(fails.is_empty(), "suffix mismatches:\n{}", fails.join("\n"));
}

#[test]
fn tags_match_corpus() {
    let corpus = read_corpus();
    let mut checked = 0;
    let mut wanted = 0;
    let mut fails = Vec::new();
    for label in ["official", "pack"] {
        let tags = tags_for(&corpus[label]);
        let got = tags_value(&tags);
        let want = corpus[label]["tags"]
            .as_object()
            .unwrap_or_else(|| panic!("{label}: tags are not an object"));
        if got.len() != want.len() {
            fails.push(format!("{label}: tag count: got {}, want {}", got.len(), want.len()));
        }
        for (key, want_value) in want {
            match got.get(key) {
                Some(got_value) if got_value == want_value => {}
                Some(got_value) => fails.push(format!("{label}.{key}: got {got_value}, want {want_value}")),
                None => fails.push(format!("{label}.{key}: missing, want {want_value}")),
            }
        }
        checked += want.len();
        wanted += want.len();
    }
    finish_count(checked, wanted, "tags");
    assert!(fails.is_empty(), "tag mismatches:\n{}", fails.join("\n"));
}

#[test]
fn tags_all_match_corpus() {
    let corpus = read_corpus();
    let mut checked = 0;
    let mut wanted = 0;
    let mut fails = Vec::new();
    for label in ["official", "pack"] {
        let tags = tags_for(&corpus[label]);
        let got = Value::Array(
            tags.all()
                .into_iter()
                .map(|tag| Value::String(tag.to_string()))
                .collect(),
        );
        let want = &corpus[label]["tags_all"];
        if &got != want {
            fails.push(format!("{label}: got {got}, want {want}"));
        }
        let count = want.as_array().map_or(0, Vec::len);
        checked += count;
        wanted += count;
    }
    finish_count(checked, wanted, "tags_all");
    assert!(fails.is_empty(), "tags_all mismatches:\n{}", fails.join("\n"));
}

#[test]
fn dialect_matches_corpus() {
    let corpus = read_corpus();
    let mut checked = 0;
    let mut wanted = 0;
    let mut fails = Vec::new();
    for label in ["official", "pack"] {
        let tags = tags_for(&corpus[label]);
        let recorded = &corpus[label]["dialect"];
        let caps = CAPS;
        let checks = [
            ("name", Value::String(NAME.to_string())),
            ("call_newlines", json!(CALL_NEWLINES)),
            (
                "caps",
                json!({
                    "supports_tool_calls": caps.supports_tool_calls,
                    "supports_parallel_tool_calls": caps.supports_parallel_tool_calls,
                    "supports_reasoning_effort": caps.supports_reasoning_effort,
                    "supports_system_role": caps.supports_system_role,
                    "supports_preserve_reasoning": caps.supports_preserve_reasoning,
                }),
            ),
            ("in_engine_vision", Value::Bool(IN_ENGINE_VISION)),
            ("stop_texts", json!([tags.end.clone()])),
            ("reasoning_close", Value::String(tags.think_end.clone())),
            ("image_pad", Value::String(tags.image_pad.clone())),
            ("image_start", Value::String(tags.image_start.clone())),
        ];
        for (key, got) in checks {
            let want = &recorded[key];
            if &got != want {
                fails.push(format!("{label}.{key}: got {got}, want {want}"));
            }
        }
        checked += 1;
        wanted += 1;
    }
    finish_count(checked, wanted, "dialect");
    assert!(fails.is_empty(), "dialect mismatches:\n{}", fails.join("\n"));
}

#[test]
fn effort_level_matches_corpus() {
    let corpus = read_corpus();
    let mut checked = 0;
    let mut wanted = 0;
    let mut fails = Vec::new();
    for label in ["official", "pack"] {
        let cases = cases(&corpus, label, "effort_level");
        wanted += cases.len();
        for (index, case) in cases.iter().enumerate() {
            let input = &case["input"];
            let level = if let Some(text) = input.as_str() {
                EffortInput::Str(text.to_string())
            } else if let Some(number) = input.as_i64() {
                EffortInput::Int(number)
            } else if input.is_null() {
                EffortInput::Null
            } else {
                fails.push(format!("{label}[{index}]: unsupported input {input}"));
                checked += 1;
                continue;
            };
            let got = effort_level(&level);
            if let Some(want) = case["output"].as_str() {
                if got.as_ref().ok() != Some(&want.to_string()) {
                    fails.push(format!(
                        "{label}[{index}] effort_level({input}): got {got:?}, want {want:?}"
                    ));
                }
            } else if let Some(message) = case["error"]["message"].as_str() {
                if got.as_ref().err() != Some(&message.to_string()) {
                    fails.push(format!(
                        "{label}[{index}] effort_level({input}): got {got:?}, want error {message:?}"
                    ));
                }
            } else {
                fails.push(format!("{label}[{index}]: no recorded output or error: {case}"));
            }
            checked += 1;
        }
    }
    finish_count(checked, wanted, "effort_level");
    assert!(fails.is_empty(), "effort_level mismatches:\n{}", fails.join("\n"));
}

#[test]
fn template_kwargs_matches_corpus() {
    let corpus = read_corpus();
    let mut checked = 0;
    let mut wanted = 0;
    let mut fails = Vec::new();
    for label in ["official", "pack"] {
        let cases = cases(&corpus, label, "template_kwargs");
        wanted += cases.len();
        for (index, case) in cases.iter().enumerate() {
            let Some(input) = case["input"].as_object() else {
                fails.push(format!("{label}[{index}]: input is not an object"));
                checked += 1;
                continue;
            };
            let got = Value::Object(template_kwargs(input));
            if got != case["output"] {
                fails.push(format!(
                    "{label}[{index}] template_kwargs({input:?}): got {got}, want {}",
                    case["output"]
                ));
            }
            checked += 1;
        }
    }
    finish_count(checked, wanted, "template_kwargs");
    assert!(fails.is_empty(), "template_kwargs mismatches:\n{}", fails.join("\n"));
}

#[test]
fn forced_opening_matches_corpus() {
    let corpus = read_corpus();
    let mut checked = 0;
    let mut wanted = 0;
    let mut fails = Vec::new();
    for label in ["official", "pack"] {
        let tags = tags_for(&corpus[label]);
        let cases = cases(&corpus, label, "forced_opening");
        wanted += cases.len();
        for (index, case) in cases.iter().enumerate() {
            let input = if case["input"].is_null() {
                None
            } else {
                case["input"].as_str()
            };
            let got = forced_opening(&tags, input);
            let want = case["output"].as_str().unwrap_or_default();
            if got != want {
                fails.push(format!(
                    "{label}[{index}] forced_opening({:?}): got {got:?}, want {want:?}",
                    case["input"]
                ));
            }
            checked += 1;
        }
    }
    finish_count(checked, wanted, "forced_opening");
    assert!(fails.is_empty(), "forced_opening mismatches:\n{}", fails.join("\n"));
}

#[test]
fn literal_tags_match_corpus() {
    let corpus = read_corpus();
    let mut checked = 0;
    let mut wanted = 0;
    let mut fails = Vec::new();
    for label in ["official", "pack"] {
        let tags = tags_for(&corpus[label]);
        let controls = tags.all();
        let got = literal_tags(&tags, &controls);
        let want = &corpus[label]["literal_tags"];
        check_literal_tags(&got, want, label, &mut fails);
        let count = want.as_array().map_or(0, Vec::len);
        checked += count;
        wanted += count;
    }
    finish_count(checked, wanted, "literal_tags");
    assert!(fails.is_empty(), "literal_tags mismatches:\n{}", fails.join("\n"));
}

#[test]
fn literal_tags_extra_match_corpus() {
    let corpus = read_corpus();
    let mut checked = 0;
    let mut wanted = 0;
    let mut fails = Vec::new();
    for label in ["official", "pack"] {
        let tags = tags_for(&corpus[label]);
        let mut controls = tags.all();
        controls.push("<|endoftext|>");
        controls.push("<think>");
        let got = literal_tags(&tags, &controls);
        let want = &corpus[label]["literal_tags_extra"];
        check_literal_tags(&got, want, label, &mut fails);
        let count = want.as_array().map_or(0, Vec::len);
        checked += count;
        wanted += count;
    }
    finish_count(checked, wanted, "literal_tags_extra");
    assert!(fails.is_empty(), "literal_tags_extra mismatches:\n{}", fails.join("\n"));
}

#[test]
fn suffix_of_matches_corpus() {
    let corpus = read_corpus();
    let render = read_render_corpus();
    let cases = section(&corpus, "suffix_of")
        .as_array()
        .unwrap_or_else(|| panic!("suffix_of is not an array"));
    let mut checked = 0;
    let mut fails = Vec::new();
    for (index, case) in cases.iter().enumerate() {
        let input = match index {
            0 => render["official"]["template"].as_str(),
            1 => render["pack"]["template"].as_str(),
            _ => case["input"].as_str(),
        };
        let Some(input) = input else {
            fails.push(format!("suffix_of[{index}]: input is not a string"));
            continue;
        };
        let got = suffix_of(input);
        if let Some(want) = case["output"].as_str() {
            if got.as_ref().ok() != Some(&want.to_string()) {
                fails.push(format!("suffix_of[{index}]: got {got:?}, want {want:?}"));
            }
        } else if let Some(message) = case["error"]["message"].as_str() {
            if got.as_ref().err() != Some(&message.to_string()) {
                fails.push(format!("suffix_of[{index}]: got {got:?}, want error {message:?}"));
            }
        } else {
            fails.push(format!("suffix_of[{index}]: no recorded output or error"));
        }
        checked += 1;
    }
    finish_count(checked, cases.len(), "suffix_of");
    assert!(fails.is_empty(), "suffix_of mismatches:\n{}", fails.join("\n"));
}

#[test]
fn parser_matches_corpus() {
    let corpus = read_corpus();
    let mut checked = 0;
    let mut wanted = 0;
    let mut fails = Vec::new();
    for label in ["official", "pack"] {
        let tags = tags_for(&corpus[label]);
        let cases = cases(&corpus, label, "parser");
        wanted += cases.len();
        for case in cases {
            let name = case["name"].as_str().unwrap_or_default();
            let thinking = case["thinking"].as_bool().unwrap_or(false);
            let stream_tools = case["stream_tools"].as_bool().unwrap_or(true);
            let tools_value = case["tools"].clone();
            let tools = if tools_value.is_null() {
                None
            } else {
                Some(&tools_value)
            };
            let mut parser = Hy4Parser::new(tags.clone(), thinking, tools, stream_tools);
            let mut got = Vec::new();
            for delta in case["deltas"].as_array().map_or_else(Vec::new, Vec::clone) {
                let Some(delta) = delta.as_str() else {
                    fails.push(format!("{label}/{name}: a delta is not a string"));
                    continue;
                };
                got.extend(parser.feed(delta));
            }
            let want = events(&case["events"]);
            if event_shapes(&got) != event_shapes(&want) {
                fails.push(format!(
                    "{label}/{name}: feed events differ:\n got  {:#?}\n want {:#?}",
                    event_shapes(&got),
                    event_shapes(&want)
                ));
            }
            let got_finish = parser.finish();
            let want_finish = events(&case["finish"]);
            if event_shapes(&got_finish) != event_shapes(&want_finish) {
                fails.push(format!(
                    "{label}/{name}: finish events differ:\n got  {:#?}\n want {:#?}",
                    event_shapes(&got_finish),
                    event_shapes(&want_finish)
                ));
            }
            checked += 1;
        }
    }
    finish_count(checked, wanted, "parser");
    assert!(
        fails.is_empty(),
        "{} parser mismatch(es):\n{}",
        fails.len(),
        fails.join("\n")
    );
}
